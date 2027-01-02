"""Continuous batching scheduler with chunked prefill, preemption, and CUDA graph buckets."""

from collections import deque
from dataclasses import dataclass, field
import time

import torch

from .attention import NAME, register
from .decoder import _check_no_sliding
from .paged_cache import PagedKVCache


@dataclass
class Request:
    """One generation request managed by ContinuousBatchEngine."""

    req_id: int
    prompt_ids: list[int]
    max_new_tokens: int
    eos_token_id: int | None = None
    output_ids: list[int] = field(default_factory=list)
    prefill_done: int = 0
    status: str = "WAITING"  # WAITING | PREFILLING | RUNNING | FINISHED
    arrival_time: float = 0.0
    first_token_time: float | None = None
    finish_time: float | None = None

    @property
    def current_context_ids(self) -> list[int]:
        """Prompt plus any already-generated tokens (used when resuming after preemption)."""
        return self.prompt_ids + self.output_ids

    @property
    def remaining_tokens(self) -> int:
        return self.max_new_tokens - len(self.output_ids)


class ContinuousBatchEngine:
    """Mini LLM serving engine with dynamic request admission, chunked prefill, and preemption.

    - Variable-length requests can arrive at any step and leave as soon as they finish.
    - Finished requests immediately return their physical KV blocks to `BlockManager`.
    - Long prompts are prefilled in `prefill_chunk_size` slices so decode steps for
      active requests are never starved.
    - Under KV pool pressure, the newest running request is preempted (blocks freed,
      re-queued with its partial output) rather than crashing with OOM.
    """

    def __init__(
        self,
        model,
        max_batch_size: int = 8,
        max_seq_len: int = 2048,
        block_size: int = 16,
        num_blocks: int | None = None,
        kv_cache: str = "int8",
        prefill_chunk_size: int = 512,
        graph_batch_sizes: tuple[int, ...] | None = None,
    ):
        _check_no_sliding(model)
        register()
        model.set_attn_implementation(NAME)
        self.model = model
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.kv_cache = kv_cache
        self.prefill_chunk_size = prefill_chunk_size
        self.device = model.device

        self.cache = PagedKVCache(
            config=model.config,
            max_batch_size=max_batch_size,
            max_seq_len=max_seq_len,
            block_size=block_size,
            num_blocks=num_blocks,
            kv_cache=kv_cache,
            device=self.device,
        )
        self.cache._paged_chunked_prefill = False
        self.cache._prefill_blocks = torch.empty(0, dtype=torch.long, device=self.device)
        self.cache._prefill_total_len = 0

        self._full_tokens = torch.zeros((max_batch_size, 1), dtype=torch.long, device=self.device)
        self._full_positions = torch.zeros((max_batch_size, 1), dtype=torch.long, device=self.device)
        torch._dynamo.mark_static_address(self._full_tokens)
        torch._dynamo.mark_static_address(self._full_positions)

        if graph_batch_sizes is None:
            buckets = [b for b in (1, 2, 4, 8, 16, 32) if b <= max_batch_size]
            if max_batch_size not in buckets:
                buckets.append(max_batch_size)
            self.graph_batch_sizes = tuple(sorted(buckets))
        else:
            self.graph_batch_sizes = tuple(sorted(graph_batch_sizes))
            if self.graph_batch_sizes[-1] < max_batch_size:
                raise ValueError("largest graph_batch_sizes bucket must be >= max_batch_size")

        self._graphs: dict[int, tuple[torch.cuda.CUDAGraph, torch.Tensor]] = {}
        self._next_req_id = 0
        self.waiting: deque[Request] = deque()
        self.prefilling: Request | None = None
        self.running: list[Request] = []
        self.finished: dict[int, Request] = {}
        self.preemptions = 0
        self.decode_steps = 0

        self._init_pools()

    def _bucket_for(self, batch_size: int) -> int:
        for b in self.graph_batch_sizes:
            if b >= batch_size:
                return b
        raise ValueError(f"batch_size {batch_size} exceeds max_batch_size {self.max_batch_size}")

    @torch.no_grad()
    def _init_pools(self) -> None:
        self.cache.bind_bucket(1)
        self.cache.slot_mapping.fill_(0)
        self.cache.block_tables.zero_()
        self.cache.context_lens.fill_(1)
        self.model(
            input_ids=self._full_tokens[:1],
            position_ids=self._full_positions[:1],
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            triton_cache=self.cache,
        )

    @torch.no_grad()
    def warmup_buckets(self, buckets: tuple[int, ...] | None = None) -> None:
        """Eagerly capture CUDA graphs for the specified (or all) batch buckets."""
        for b in (buckets if buckets is not None else self.graph_batch_sizes):
            self._ensure_graph(b)

    @torch.no_grad()
    def _ensure_graph(self, bucket: int) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        if bucket in self._graphs:
            return self._graphs[bucket]

        self.cache._paged_chunked_prefill = False
        self.cache.bind_bucket(bucket)
        self.cache.slot_mapping.fill_(-1)
        self.cache.block_tables.zero_()
        self.cache.context_lens.fill_(1)
        tokens_view = self._full_tokens[:bucket]
        pos_view = self._full_positions[:bucket]
        tokens_view.zero_()
        pos_view.zero_()

        def forward_bucket(toks, pos):
            return self.model(
                input_ids=toks,
                position_ids=pos,
                past_key_values=self.cache,
                use_cache=True,
                logits_to_keep=1,
                triton_cache=self.cache,
            ).logits[:, -1]

        compiled = torch.compile(forward_bucket)
        for _ in range(3):
            compiled(tokens_view, pos_view)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            logits_out = compiled(tokens_view, pos_view)
        self._graphs[bucket] = (graph, logits_out)
        return graph, logits_out

    def add_request(
        self,
        prompt_ids: torch.Tensor | list[int],
        max_new_tokens: int,
        eos_token_id: int | None = None,
    ) -> int:
        """Enqueue a new request and return its `req_id`."""
        ids = prompt_ids.reshape(-1).tolist() if torch.is_tensor(prompt_ids) else list(prompt_ids)
        if len(ids) == 0 or len(ids) >= self.max_seq_len:
            raise ValueError(f"prompt length {len(ids)} must be in 1..{self.max_seq_len - 1}")
        if self._blocks_needed_for(len(ids)) > self.cache.num_blocks:
            raise ValueError(f"prompt exceeds paged KV pool capacity (num_blocks={self.cache.num_blocks})")
        req_id = self._next_req_id
        self._next_req_id += 1
        req = Request(
            req_id=req_id,
            prompt_ids=ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            arrival_time=time.perf_counter(),
        )
        self.waiting.append(req)
        return req_id

    @property
    def has_unfinished(self) -> bool:
        return bool(self.waiting or self.prefilling is not None or self.running)

    def _blocks_needed_for(self, n_tokens: int) -> int:
        return (n_tokens + self.block_size - 1) // self.block_size

    def _free_and_finish(self, req: Request) -> None:
        self.cache.block_manager.free_seq(req.req_id)
        req.status = "FINISHED"
        req.finish_time = time.perf_counter()
        self.finished[req.req_id] = req

    def _preempt_one(self) -> None:
        """Evict the newest running request to free KV blocks under memory pressure."""
        victim = self.running.pop()
        self.cache.block_manager.free_seq(victim.req_id)
        victim.prefill_done = 0
        victim.status = "WAITING"
        self.waiting.appendleft(victim)
        self.preemptions += 1

    @torch.no_grad()
    def _prefill_one_chunk(self, req: Request) -> None:
        """Run one chunk of prefill for `req` (up to `self.prefill_chunk_size` tokens)."""
        bm = self.cache.block_manager
        full_ids = req.current_context_ids
        start = req.prefill_done
        end = min(start + self.prefill_chunk_size, len(full_ids))
        chunk_len = end - start

        # Allocate physical slots for this chunk
        if start == 0:
            slots = bm.allocate_seq(req.req_id, chunk_len)
        else:
            slots = [bm.append_slot(req.req_id) for _ in range(chunk_len)]

        chunk_tensor = torch.tensor([full_ids[start:end]], dtype=torch.long, device=self.device)
        pos_tensor = torch.arange(start, end, dtype=torch.long, device=self.device)[None]

        # Single-token chunk or continuation chunk uses paged_chunked_prefill_attention
        use_chunked_attn = (start > 0) or (chunk_len == 1)
        self.cache._paged_chunked_prefill = use_chunked_attn
        if use_chunked_attn:
            self.cache._prefill_blocks = torch.tensor(
                bm.seq_blocks[req.req_id], dtype=torch.long, device=self.device
            )
            self.cache._prefill_total_len = end
        if chunk_len == 1:
            self.cache.bind_bucket(1)
            self.cache.slot_mapping[0] = slots[0]
        else:
            self.cache.prefill_slots = torch.tensor(slots, dtype=torch.int32, device=self.device)

        try:
            out = self.model(
                input_ids=chunk_tensor,
                position_ids=pos_tensor,
                past_key_values=self.cache,
                use_cache=True,
                logits_to_keep=1,
                triton_cache=self.cache,
            )
        finally:
            self.cache._paged_chunked_prefill = False

        req.prefill_done = end
        if req.prefill_done == len(full_ids):
            # Prefill complete -> emit first (or resumed next) token
            tok = int(out.logits[0, -1].argmax(-1).item())
            now = time.perf_counter()
            if req.first_token_time is None:
                req.first_token_time = now
            req.output_ids.append(tok)
            self.prefilling = None
            if (
                req.remaining_tokens <= 0
                or (req.eos_token_id is not None and tok == req.eos_token_id)
                or len(req.current_context_ids) >= self.max_seq_len
            ):
                self._free_and_finish(req)
            else:
                req.status = "RUNNING"
                self.running.append(req)

    @torch.no_grad()
    def step(self) -> list[Request]:
        """Execute one scheduling iteration: admit/chunk-prefill + one batched decode step.

        Returns the list of requests that finished on this step.
        """
        bm = self.cache.block_manager
        finished_now: list[Request] = []

        # 1. Advance an in-progress chunked prefill, or admit a waiting request if capacity permits
        if self.prefilling is not None:
            req = self.prefilling
            rem = len(req.current_context_ids) - req.prefill_done
            chunk_len = min(self.prefill_chunk_size, rem)
            cur_len = bm.seq_lens[req.req_id]
            need = self._blocks_needed_for(cur_len + chunk_len) - len(bm.seq_blocks[req.req_id])
            while bm.num_free_blocks < need and self.running:
                self._preempt_one()
            if bm.num_free_blocks >= need:
                self._prefill_one_chunk(req)
                if req.status == "FINISHED":
                    finished_now.append(req)
        elif self.waiting and len(self.running) < self.max_batch_size:
            cand = self.waiting[0]
            first_chunk = min(self.prefill_chunk_size, len(cand.current_context_ids))
            need = self._blocks_needed_for(first_chunk)
            # Admit only if there is headroom for first chunk + at least 1 decode block per running seq
            reserve = sum(1 for r in self.running if bm.seq_lens[r.req_id] % self.block_size == 0)
            if bm.num_free_blocks >= need + reserve:
                self.waiting.popleft()
                cand.status = "PREFILLING"
                self.prefilling = cand
                self._prefill_one_chunk(cand)
                if cand.status == "FINISHED":
                    finished_now.append(cand)

        if not self.running:
            return finished_now

        # 2. Ensure enough free blocks for 1 decode step across all running requests (preempt if needed)
        while True:
            need_decode = sum(1 for r in self.running if bm.seq_lens[r.req_id] % self.block_size == 0)
            if bm.num_free_blocks >= need_decode:
                break
            if len(self.running) == 1 and self.prefilling is None:
                raise RuntimeError(
                    f"Single request exceeds paged KV pool capacity (num_blocks={bm.num_blocks})"
                )
            self._preempt_one()
            if not self.running:
                # An unfinished prefill still owns blocks. Let it advance before resuming the decoder.
                return finished_now

        # 3. Run one batched CUDA-graph decode step for all running requests
        B = len(self.running)
        bucket = self._bucket_for(B)
        graph, logits_out = self._ensure_graph(bucket)
        self.cache.bind_bucket(bucket)

        tok_cpu = torch.zeros((bucket, 1), dtype=torch.long)
        pos_cpu = torch.zeros((bucket, 1), dtype=torch.long)
        slots_cpu = torch.full((bucket,), -1, dtype=torch.int32)
        ctx_cpu = torch.zeros((bucket,), dtype=torch.int32)
        bt_cpu = torch.zeros((bucket, self.cache.max_blocks_per_seq), dtype=torch.int32)

        for row, req in enumerate(self.running):
            cur_len = bm.seq_lens[req.req_id]
            slot = bm.append_slot(req.req_id)
            tok_cpu[row, 0] = req.output_ids[-1]
            pos_cpu[row, 0] = cur_len
            slots_cpu[row] = slot
            ctx_cpu[row] = cur_len + 1
            blocks = bm.seq_blocks[req.req_id]
            bt_cpu[row, :len(blocks)] = torch.tensor(blocks, dtype=torch.int32)

        self._full_tokens[:bucket].copy_(tok_cpu, non_blocking=True)
        self._full_positions[:bucket].copy_(pos_cpu, non_blocking=True)
        self.cache._full_slot_mapping[:bucket].copy_(slots_cpu, non_blocking=True)
        self.cache._full_context_lens[:bucket].copy_(ctx_cpu, non_blocking=True)
        self.cache._full_block_tables[:bucket].copy_(bt_cpu, non_blocking=True)

        graph.replay()
        self.decode_steps += 1
        next_toks = logits_out[:B].argmax(-1).tolist()

        still_running: list[Request] = []
        for req, tok in zip(self.running, next_toks):
            req.output_ids.append(tok)
            if (
                req.remaining_tokens <= 0
                or (req.eos_token_id is not None and tok == req.eos_token_id)
                or bm.seq_lens[req.req_id] + 1 >= self.max_seq_len
            ):
                self._free_and_finish(req)
                finished_now.append(req)
            else:
                still_running.append(req)
        self.running = still_running
        return finished_now

    @torch.no_grad()
    def run_all(self) -> dict[int, Request]:
        """Run the scheduler until all enqueued requests finish."""
        while self.has_unfinished:
            self.step()
        return self.finished
