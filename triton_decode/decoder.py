"""Greedy decoding with whole-step CUDA graphs (single-sequence & paged batched)."""

import torch
from transformers import StaticCache

from .attention import NAME, register
from .int4_cache import Int4StaticCache
from .int8_cache import Int8StaticCache
from .paged_cache import PagedKVCache


def _check_no_sliding(model) -> None:
    text_cfg = model.config.get_text_config(decoder=True)
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types and any(t == "sliding_attention" for t in layer_types):
        raise ValueError("sliding window layers are not supported")
    if getattr(text_cfg, "sliding_window", None) is not None and not layer_types:
        raise ValueError("sliding window layers are not supported")


class Decoder:
    """Decode one sequence at a time with a Hugging Face causal LM.

    Supports `kv_cache="fp16"` (contiguous StaticCache with seq_len early-exit)
    and `kv_cache="int8"` (per-token, per-KV-head symmetric INT8 KV cache).
    """

    def __init__(self, model, max_len, attn_implementation=NAME, kv_cache="fp16"):
        if kv_cache not in ("fp16", "int8", "int4"):
            raise ValueError(f"kv_cache must be 'fp16', 'int8', or 'int4', got {kv_cache!r}")
        if kv_cache in ("int8", "int4") and attn_implementation != NAME:
            raise ValueError(f"kv_cache={kv_cache!r} requires attn_implementation='triton_decode'")
        register()
        model.set_attn_implementation(attn_implementation)
        self.model, self.max_len = model, max_len
        self.attn_implementation = attn_implementation
        self.kv_cache = kv_cache
        if kv_cache == "int4":
            _check_no_sliding(model)
            self.cache = Int4StaticCache(config=model.config, max_cache_len=max_len)
        elif kv_cache == "int8":
            _check_no_sliding(model)
            self.cache = Int8StaticCache(config=model.config, max_cache_len=max_len)
        else:
            self.cache = StaticCache(config=model.config, max_cache_len=max_len)
            if any(getattr(layer, "is_sliding", False) for layer in self.cache.layers):
                raise ValueError("sliding window layers are not supported")
        device = model.device
        self._token = torch.zeros(1, 1, dtype=torch.long, device=device)
        self._position = torch.zeros(1, dtype=torch.long, device=device)
        self._record()

    def _forward(self, tokens, positions):
        extra = {"triton_cache": self.cache} if self.attn_implementation == NAME else {}
        out = self.model(
            input_ids=tokens,
            position_ids=positions[None],
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            **extra,
        )
        return out.logits[:, -1]

    @torch.no_grad()
    def _record(self):
        self._forward(self._token, self._position)
        step = torch.compile(self._forward)
        for _ in range(3):
            self.cache.reset()
            step(self._token, self._position)
        self.cache.reset()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._logits = step(self._token, self._position)
        self.cache.reset()

    @torch.no_grad()
    def prefill(self, input_ids):
        """Start a new sequence. Returns the logits of the last token."""
        if input_ids.shape[0] != 1:
            raise ValueError("only batch size 1 is supported")
        n = input_ids.shape[1]
        if n >= self.max_len:
            raise ValueError(f"prompt has {n} tokens but max_len is {self.max_len}")
        self.cache.reset()
        self._length = n
        return self._forward(input_ids, torch.arange(n, device=input_ids.device))

    @torch.no_grad()
    def step(self, token):
        """Append one token and return the logits for the next one."""
        if self._length >= self.max_len:
            raise ValueError(f"the cache is full ({self.max_len} tokens)")
        self._token.fill_(token) if isinstance(token, int) else self._token.copy_(token)
        self._position.fill_(self._length)
        self._length += 1
        self._graph.replay()
        return self._logits

    def generate(self, input_ids, max_new_tokens, eos_token_id=None):
        """Yield greedily chosen token ids."""
        token = self.prefill(input_ids).argmax(-1).item()
        for i in range(max_new_tokens):
            yield token
            if token == eos_token_id or i + 1 == max_new_tokens:
                return
            token = self.step(token).argmax(-1).item()


class BatchedDecoder:
    """Batched greedy decoder backed by PagedKVCache and per-bucket CUDA graphs."""

    def __init__(
        self,
        model,
        max_batch_size: int = 8,
        max_seq_len: int = 2048,
        block_size: int = 16,
        num_blocks: int | None = None,
        kv_cache: str = "fp16",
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
        self._active_seq_ids: list[int] = []
        self._initialized_pools = False
        self._init_pools()

    def _bucket_for(self, batch_size: int) -> int:
        for b in self.graph_batch_sizes:
            if b >= batch_size:
                return b
        raise ValueError(f"batch_size {batch_size} exceeds max_batch_size {self.max_batch_size}")

    @torch.no_grad()
    def _init_pools(self) -> None:
        if self._initialized_pools:
            return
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
        self._initialized_pools = True

    @torch.no_grad()
    def _ensure_graph(self, bucket: int) -> tuple[torch.cuda.CUDAGraph, torch.Tensor]:
        if bucket in self._graphs:
            return self._graphs[bucket]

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

    def _sync_block_tables(self, bucket: int) -> None:
        bm = self.cache.block_manager
        bt_cpu = torch.zeros((bucket, self.cache.max_blocks_per_seq), dtype=torch.int32)
        for row, seq_id in enumerate(self._active_seq_ids):
            blocks = bm.seq_blocks[seq_id]
            bt_cpu[row, :len(blocks)] = torch.tensor(blocks, dtype=torch.int32)
        self.cache._full_block_tables[:bucket].copy_(bt_cpu, non_blocking=True)

    @torch.no_grad()
    def prefill(self, prompts: list[torch.Tensor]) -> torch.Tensor:
        """Prefill variable-length prompts `[1, L_i]` or `[L_i]`. Returns `[B, vocab]`."""
        B = len(prompts)
        if B == 0 or B > self.max_batch_size:
            raise ValueError(f"batch size must be in 1..{self.max_batch_size}, got {B}")

        bucket = self._bucket_for(B)
        self._ensure_graph(bucket)

        self.cache.block_manager.reset()
        self._active_seq_ids = []
        last_logits = []

        for seq_id, p in enumerate(prompts):
            ids = p.unsqueeze(0) if p.ndim == 1 else p
            if ids.shape[0] != 1:
                raise ValueError("each prompt must be 1D [L] or [1, L]")
            n = ids.shape[1]
            if n == 0 or n >= self.max_seq_len:
                raise ValueError(f"prompt length {n} must be in 1..{self.max_seq_len - 1}")
            ids = ids.to(self.device)
            slots = self.cache.block_manager.allocate_seq(seq_id, n)
            self._active_seq_ids.append(seq_id)
            if n == 1:
                self.cache.bind_bucket(1)
                self.cache.slot_mapping[0] = slots[0]
                self.cache.block_tables[0, 0] = slots[0] // self.block_size
                self.cache.context_lens[0] = 1
                out = self.model(
                    input_ids=ids,
                    position_ids=torch.zeros((1, 1), dtype=torch.long, device=self.device),
                    past_key_values=self.cache,
                    use_cache=True,
                    logits_to_keep=1,
                    triton_cache=self.cache,
                )
            else:
                self.cache.prefill_slots = torch.tensor(slots, dtype=torch.int32, device=self.device)
                out = self.model(
                    input_ids=ids,
                    position_ids=torch.arange(n, dtype=torch.long, device=self.device)[None],
                    past_key_values=self.cache,
                    use_cache=True,
                    logits_to_keep=1,
                    triton_cache=self.cache,
                )
            last_logits.append(out.logits[:, -1])

        return torch.cat(last_logits, dim=0)

    @torch.no_grad()
    def step(self, tokens: torch.Tensor) -> torch.Tensor:
        """Advance all active sequences by 1 token via one CUDA graph replay."""
        B = len(self._active_seq_ids)
        if B == 0:
            raise RuntimeError("call prefill() before step()")
        bucket = self._bucket_for(B)
        graph, logits_out = self._ensure_graph(bucket)
        self.cache.bind_bucket(bucket)

        tok = tokens.reshape(B, 1).to(self.device, dtype=torch.long)
        bm = self.cache.block_manager

        slots_cpu = torch.full((bucket,), -1, dtype=torch.int32)
        ctx_cpu = torch.zeros((bucket,), dtype=torch.int32)
        pos_cpu = torch.zeros((bucket, 1), dtype=torch.long)

        for row, seq_id in enumerate(self._active_seq_ids):
            cur_len = bm.seq_lens[seq_id]
            if cur_len >= self.max_seq_len:
                raise ValueError(f"sequence {seq_id} reached max_seq_len ({self.max_seq_len})")
            slot = bm.append_slot(seq_id)
            slots_cpu[row] = slot
            pos_cpu[row, 0] = cur_len
            ctx_cpu[row] = cur_len + 1

        self._full_tokens[:B].copy_(tok, non_blocking=True)
        if B < bucket:
            self._full_tokens[B:bucket].zero_()
        self._full_positions[:bucket].copy_(pos_cpu, non_blocking=True)
        self.cache._full_slot_mapping[:bucket].copy_(slots_cpu, non_blocking=True)
        self.cache._full_context_lens[:bucket].copy_(ctx_cpu, non_blocking=True)
        self._sync_block_tables(bucket)

        graph.replay()
        return logits_out[:B]

    def generate(self, prompts: list[torch.Tensor], max_new_tokens: int, eos_token_id: int | None = None):
        """Greedy-decode a batch of variable-length prompts. Returns list[list[int]]."""
        logits = self.prefill(prompts)
        B = len(prompts)
        next_tokens = logits.argmax(-1)
        outputs = [[next_tokens[i].item()] for i in range(B)]
        finished = [eos_token_id is not None and outputs[i][0] == eos_token_id for i in range(B)]

        for _ in range(1, max_new_tokens):
            if all(finished):
                break
            logits = self.step(next_tokens)
            next_tokens = logits.argmax(-1)
            for i in range(B):
                if not finished[i]:
                    tok = next_tokens[i].item()
                    outputs[i].append(tok)
                    if eos_token_id is not None and tok == eos_token_id:
                        finished[i] = True
        return outputs
