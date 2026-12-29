"""Speculative decoding with short-query (Q_len=K) split-KV Triton verify kernels and CUDA graphs.

During speculative verification, a single forward pass evaluates K tokens
(1 confirmed token + K-1 draft tokens) against a long KV cache of length S.
Because G * K is tiny (e.g. 2 * 5 = 10 <= 16), all K query positions for a KV
head share the same Tensor-Core tile and the exact same KV DRAM read as K=1.
"""

import torch
import triton
import triton.language as tl
from transformers import StaticCache

from .attention import NAME, _choose_split_config, register
from .decoder import Decoder, _check_no_sliding
from .int8_cache import Int8StaticCache


# ---------------------------------------------------------------------------
# 1. Short-query (Q_len=K) Causal Split-KV Verify Kernels (FP16/BF16 & INT8)
# ---------------------------------------------------------------------------

@triton.jit
def _partial_verify_fp(
    q, k, v, total_len_ptr, out_max, out_sum, out_v,
    stride_qh, stride_qk, stride_kh, stride_ks,
    n_splits, scale,
    G: tl.constexpr, K: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr, GK_PAD: tl.constexpr, DTYPE: tl.constexpr,
):
    h = tl.program_id(0)   # KV head
    sp = tl.program_id(1)  # split along KV sequence

    total_len = tl.load(total_len_ptr)
    split_start = sp * (C * TILES_PER_SPLIT)
    if split_start >= total_len:
        return

    GK: tl.constexpr = G * K
    gk = tl.arange(0, GK_PAD)
    gk_valid = gk < GK
    g_idx = gk // K
    k_idx = gk % K
    d = tl.arange(0, D)
    i = tl.arange(0, C)

    # Load all G * K query vectors sharing KV head `h`: shape [GK_PAD, D]
    q_off = (h * G + g_idx[:, None]) * stride_qh + k_idx[:, None] * stride_qk + d[None, :]
    query = tl.load(q + q_off, mask=gk_valid[:, None], other=0.0).to(DTYPE)

    # Causal upper bound for each query position: prefix_len + k_idx = total_len - K + k_idx
    q_pos = (total_len - K) + k_idx  # [GK_PAD]

    m_acc = tl.full((GK_PAD,), float("-inf"), dtype=tl.float32)
    s_acc = tl.zeros((GK_PAD,), dtype=tl.float32)
    o_acc = tl.zeros((GK_PAD, D), dtype=tl.float32)

    base_kv = h * stride_kh
    for t in tl.static_range(0, TILES_PER_SPLIT):
        tile_start = split_start + t * C
        if tile_start < total_len:
            pos = tile_start + i
            k_valid = pos < total_len
            kv_off = base_kv + pos[:, None] * stride_ks + d[None, :]

            keys = tl.load(k + kv_off, mask=k_valid[:, None], other=0.0)
            score = tl.dot(query, tl.trans(keys)).to(tl.float32) * scale

            # Causal mask: pos <= q_pos[gk] (and pos < total_len)
            causal = (pos[None, :] <= q_pos[:, None]) & k_valid[None, :]
            score = tl.where(causal, score, float("-inf"))

            m_blk = tl.max(score, axis=1)
            m_new = tl.maximum(m_acc, m_blk)
            alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
            p = tl.where(causal, tl.exp(score - m_new[:, None]), 0.0)

            values = tl.load(v + kv_off, mask=k_valid[:, None], other=0.0)
            o_blk = tl.dot(p.to(DTYPE), values).to(tl.float32)

            s_acc = s_acc * alpha + tl.sum(p, axis=1)
            o_acc = o_acc * alpha[:, None] + o_blk
            m_acc = m_new

    dst = (h * GK + gk) * n_splits + sp
    tl.store(out_max + dst, m_acc, mask=gk_valid)
    tl.store(out_sum + dst, s_acc, mask=gk_valid)
    tl.store(out_v + dst[:, None] * D + d[None, :], o_acc, mask=gk_valid[:, None])


@triton.jit
def _partial_verify_int8(
    q, k, v, k_scales, v_scales, total_len_ptr, out_max, out_sum, out_v,
    stride_qh, stride_qk, stride_kh, stride_ks, stride_sh,
    n_splits, scale,
    G: tl.constexpr, K: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr, GK_PAD: tl.constexpr, DTYPE: tl.constexpr,
):
    h = tl.program_id(0)
    sp = tl.program_id(1)

    total_len = tl.load(total_len_ptr)
    split_start = sp * (C * TILES_PER_SPLIT)
    if split_start >= total_len:
        return

    GK: tl.constexpr = G * K
    gk = tl.arange(0, GK_PAD)
    gk_valid = gk < GK
    g_idx = gk // K
    k_idx = gk % K
    d = tl.arange(0, D)
    i = tl.arange(0, C)

    q_off = (h * G + g_idx[:, None]) * stride_qh + k_idx[:, None] * stride_qk + d[None, :]
    query = tl.load(q + q_off, mask=gk_valid[:, None], other=0.0).to(DTYPE)
    q_pos = (total_len - K) + k_idx

    m_acc = tl.full((GK_PAD,), float("-inf"), dtype=tl.float32)
    s_acc = tl.zeros((GK_PAD,), dtype=tl.float32)
    o_acc = tl.zeros((GK_PAD, D), dtype=tl.float32)

    base_kv = h * stride_kh
    base_s = h * stride_sh
    for t in tl.static_range(0, TILES_PER_SPLIT):
        tile_start = split_start + t * C
        if tile_start < total_len:
            pos = tile_start + i
            k_valid = pos < total_len
            kv_off = base_kv + pos[:, None] * stride_ks + d[None, :]
            s_off = base_s + pos

            keys_i8 = tl.load(k + kv_off, mask=k_valid[:, None], other=0)
            ks = tl.load(k_scales + s_off, mask=k_valid, other=0.0).to(tl.float32) * scale
            score = tl.dot(query, tl.trans(keys_i8.to(DTYPE))).to(tl.float32) * ks[None, :]

            causal = (pos[None, :] <= q_pos[:, None]) & k_valid[None, :]
            score = tl.where(causal, score, float("-inf"))

            m_blk = tl.max(score, axis=1)
            m_new = tl.maximum(m_acc, m_blk)
            alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
            p = tl.where(causal, tl.exp(score - m_new[:, None]), 0.0)

            values_i8 = tl.load(v + kv_off, mask=k_valid[:, None], other=0)
            vs = tl.load(v_scales + s_off, mask=k_valid, other=0.0).to(tl.float32)
            vs_max = tl.maximum(tl.max(vs, axis=0), 1e-6)
            p_scaled = (p * (vs / vs_max)[None, :]).to(DTYPE)
            o_blk = tl.dot(p_scaled, values_i8.to(DTYPE)).to(tl.float32) * vs_max

            s_acc = s_acc * alpha + tl.sum(p, axis=1)
            o_acc = o_acc * alpha[:, None] + o_blk
            m_acc = m_new

    dst = (h * GK + gk) * n_splits + sp
    tl.store(out_max + dst, m_acc, mask=gk_valid)
    tl.store(out_sum + dst, s_acc, mask=gk_valid)
    tl.store(out_v + dst[:, None] * D + d[None, :], o_acc, mask=gk_valid[:, None])


@triton.jit
def _merge_verify(
    in_max, in_sum, in_v, total_len_ptr, out,
    stride_oh, stride_ok, n_splits,
    K: tl.constexpr, SPLIT_LEN: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr, DTYPE: tl.constexpr,
):
    row = tl.program_id(0)  # 0 .. H * K - 1
    head = row // K
    qi = row % K

    total_len = tl.load(total_len_ptr)
    # Query `qi` only attends up to prefix_len + qi + 1 = total_len - K + qi + 1
    active_len = total_len - K + qi + 1
    n_active = (active_len + SPLIT_LEN - 1) // SPLIT_LEN

    d = tl.arange(0, D)
    if n_active <= 0:
        tl.store(out + head * stride_oh + qi * stride_ok + d, tl.zeros((D,), dtype=DTYPE))
        return

    base = row * n_splits
    m_acc = float("-inf")
    s_acc = 0.0
    v_acc = tl.zeros((D,), dtype=tl.float32)

    for c0 in range(0, n_active, BLOCK_N):
        c = c0 + tl.arange(0, BLOCK_N)
        valid = c < n_active
        m = tl.load(in_max + base + c, mask=valid, other=float("-inf"))
        s = tl.load(in_sum + base + c, mask=valid, other=0.0)
        v = tl.load(in_v + (base + c[:, None]) * D + d[None, :], mask=valid[:, None], other=0.0)
        m_blk = tl.max(m, axis=0)
        m_new = tl.maximum(m_acc, m_blk)
        alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
        w = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_new))
        s_acc = s_acc * alpha + tl.sum(s * w, axis=0)
        v_acc = v_acc * alpha + tl.sum(v * w[:, None], axis=0)
        m_acc = m_new

    out_h = v_acc / s_acc
    tl.store(out + head * stride_oh + qi * stride_ok + d, out_h.to(DTYPE))


@torch.library.custom_op("triton_decode::verify_attention_causal", mutates_args=())
def _verify_attention_causal_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, total_len: torch.Tensor, scale: float
) -> torch.Tensor:
    _, H, K, D = q.shape
    KV, S = k.shape[1], k.shape[2]
    G = H // KV
    C, tiles = _choose_split_config(S)
    split_len = C * tiles
    n_splits = (S + split_len - 1) // split_len
    total_len_1d = total_len.reshape(-1)

    out = torch.empty_like(q)
    part_max = torch.empty(H * K * n_splits, dtype=torch.float32, device=q.device)
    part_sum = torch.empty(H * K * n_splits, dtype=torch.float32, device=q.device)
    part_v = torch.empty(H * K * n_splits * D, dtype=torch.float32, device=q.device)
    tl_dtype = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    gk_pad = max(16, triton.next_power_of_2(G * K))

    _partial_verify_fp[(KV, n_splits)](
        q, k, v, total_len_1d, part_max, part_sum, part_v,
        q.stride(1), q.stride(2), k.stride(1), k.stride(2),
        n_splits, scale,
        G=G, K=K, D=D, C=C, TILES_PER_SPLIT=tiles, GK_PAD=gk_pad, DTYPE=tl_dtype,
        num_warps=4, num_stages=2,
    )
    _merge_verify[(H * K,)](
        part_max, part_sum, part_v, total_len_1d, out,
        out.stride(1), out.stride(2), n_splits,
        K=K, SPLIT_LEN=split_len, D=D, BLOCK_N=32, DTYPE=tl_dtype,
        num_warps=4,
    )
    return out


@_verify_attention_causal_op.register_fake
def _(q, k, v, total_len, scale):
    return torch.empty_like(q)


def verify_attention_causal(q, k, v, total_len, scale):
    """Short-query causal split-KV attention for verifying K tokens in FP16/BF16.

    q: [1, H, K, D], k/v: [1, KV, S, D], total_len: 0D/1D GPU tensor = prefix_len + K.
    """
    return _verify_attention_causal_op(q.contiguous(), k, v, total_len, float(scale))


@torch.library.custom_op("triton_decode::verify_attention_int8", mutates_args=())
def _verify_attention_int8_op(
    q: torch.Tensor,
    k_int8: torch.Tensor,
    v_int8: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    total_len: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    _, H, K, D = q.shape
    KV, S = k_int8.shape[1], k_int8.shape[2]
    G = H // KV
    C, tiles = _choose_split_config(S)
    split_len = C * tiles
    n_splits = (S + split_len - 1) // split_len
    total_len_1d = total_len.reshape(-1)

    out = torch.empty_like(q)
    part_max = torch.empty(H * K * n_splits, dtype=torch.float32, device=q.device)
    part_sum = torch.empty(H * K * n_splits, dtype=torch.float32, device=q.device)
    part_v = torch.empty(H * K * n_splits * D, dtype=torch.float32, device=q.device)
    tl_dtype = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    gk_pad = max(16, triton.next_power_of_2(G * K))

    _partial_verify_int8[(KV, n_splits)](
        q, k_int8, v_int8, k_scales, v_scales, total_len_1d, part_max, part_sum, part_v,
        q.stride(1), q.stride(2), k_int8.stride(1), k_int8.stride(2), k_scales.stride(1),
        n_splits, scale,
        G=G, K=K, D=D, C=C, TILES_PER_SPLIT=tiles, GK_PAD=gk_pad, DTYPE=tl_dtype,
        num_warps=4, num_stages=2,
    )
    _merge_verify[(H * K,)](
        part_max, part_sum, part_v, total_len_1d, out,
        out.stride(1), out.stride(2), n_splits,
        K=K, SPLIT_LEN=split_len, D=D, BLOCK_N=32, DTYPE=tl_dtype,
        num_warps=4,
    )
    return out


@_verify_attention_int8_op.register_fake
def _(q, k_int8, v_int8, k_scales, v_scales, total_len, scale):
    return torch.empty_like(q)


def verify_attention_int8(q, k_int8, v_int8, k_scales, v_scales, total_len, scale):
    """Short-query causal split-KV attention for verifying K tokens against INT8 KV cache."""
    return _verify_attention_int8_op(
        q.contiguous(), k_int8, v_int8, k_scales, v_scales, total_len, float(scale)
    )


# ---------------------------------------------------------------------------
# 2. Drafters (Zero-VRAM N-gram / Prompt Lookup & Draft-Model)
# ---------------------------------------------------------------------------


def _logits_to_probs(
    logits: torch.Tensor, temperature: float, top_p: float = 1.0, top_k: int = 0
) -> torch.Tensor:
    """Convert `[..., vocab]` logits to filtered probability distribution in float32."""
    scaled = logits.float() / temperature
    if top_k > 0 and top_k < scaled.shape[-1]:
        kth = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cumprobs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        remove = cumprobs > top_p
        # Always keep at least the top-1 token
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
    return torch.softmax(scaled, dim=-1)


def _sample_categorical(probs: torch.Tensor, generator: torch.Generator | None = None) -> int:
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


class NgramDrafter:
    """Zero-VRAM prompt-lookup / n-gram drafter (searches most recent matching suffix)."""

    def __init__(self, max_ngram: int = 4, min_ngram: int = 2, fallback_token: int = 0):
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram
        self.fallback_token = fallback_token
        self._history: list[int] = []
        self._index: dict[tuple[int, ...], int] = {}

    def reset(self, prompt_tokens: list[int]) -> None:
        self._history = list(prompt_tokens)
        self._index.clear()
        L = len(self._history)
        for n in range(self.min_ngram, self.max_ngram + 1):
            for i in range(0, L - n):
                self._index[tuple(self._history[i:i + n])] = i + n

    def append(self, tokens: list[int]) -> None:
        for tok in tokens:
            self._history.append(tok)
            L = len(self._history)
            for n in range(self.min_ngram, self.max_ngram + 1):
                if L > n:
                    # Index the n-gram ending at L-2 so it points to L-1 (the token that followed it)
                    self._index[tuple(self._history[L - n - 1:L - 1])] = L - 1

    def draft(self, num_tokens: int) -> list[int]:
        L = len(self._history)
        for n in range(self.max_ngram, self.min_ngram - 1, -1):
            if L < n:
                continue
            key = tuple(self._history[L - n:])
            pos = self._index.get(key)
            if pos is not None and pos < L:
                cand = self._history[pos:pos + num_tokens]
                if len(cand) < num_tokens:
                    cand = cand + [cand[-1] if cand else self.fallback_token] * (num_tokens - len(cand))
                return cand
        return [self._history[-1] if self._history else self.fallback_token] * num_tokens


class ModelDrafter:
    """Small draft-model drafter running on triton_decode.Decoder CUDA graph."""

    def __init__(self, draft_model, max_len: int, kv_cache: str = "fp16"):
        self.decoder = Decoder(draft_model, max_len=max_len, kv_cache=kv_cache)
        self._last_confirmed = 0

    def reset(self, prompt_ids: torch.Tensor, first_token: int) -> None:
        self.decoder.prefill(prompt_ids)
        self._last_confirmed = first_token

    def draft(self, num_tokens: int) -> list[int]:
        tok = self._last_confirmed
        drafts = []
        for _ in range(num_tokens):
            tok = self.decoder.step(tok).argmax(-1).item()
            drafts.append(tok)
        return drafts

    def draft_with_probs(
        self,
        num_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        top_k: int = 0,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], list[torch.Tensor]]:
        tok = self._last_confirmed
        drafts, q_dists = [], []
        for _ in range(num_tokens):
            logits = self.decoder.step(tok)[0]
            probs = _logits_to_probs(logits, temperature, top_p=top_p, top_k=top_k)
            tok = _sample_categorical(probs, generator=generator)
            drafts.append(tok)
            q_dists.append(probs)
        return drafts, q_dists

    def sync_accepted(self, accepted_len: int, bonus_token: int, last_draft: int | None = None) -> None:
        """Align draft KV cache length with target's accepted prefix."""
        target_len = self._confirmed_len + accepted_len
        # When all draft tokens are accepted, the last draft token has not yet been
        # written into the draft KV cache; advance by 1 step to populate it.
        if target_len > self.decoder._length and last_draft is not None:
            self.decoder.step(last_draft)
        for layer in self.decoder.cache.layers:
            layer.cumulative_length.fill_(target_len)
        self.decoder._length = target_len
        self._confirmed_len = target_len
        self._last_confirmed = bonus_token


# ---------------------------------------------------------------------------
# 3. Whole-Step Verify CUDA Graph SpeculativeDecoder
# ---------------------------------------------------------------------------

class SpeculativeDecoder:
    """Lossless greedy speculative decoding with whole-step K-token verify CUDA graph.

    Every verify step evaluates K = `num_speculative_tokens + 1` tokens in one
    CUDA graph replay (1 confirmed token + `num_speculative_tokens` draft tokens),
    accepts the longest exact greedy prefix `a` plus 1 bonus token (`a + 1` tokens
    emitted per verify step), and rolls back `cumulative_length` in-place with
    zero KV copies.
    """

    def __init__(
        self,
        model,
        max_len: int,
        num_speculative_tokens: int = 4,
        kv_cache: str = "int8",
        drafter=None,
    ):
        if num_speculative_tokens < 1 or num_speculative_tokens > 15:
            raise ValueError("num_speculative_tokens must be in 1..15")
        if kv_cache not in ("fp16", "int8"):
            raise ValueError(f"kv_cache must be 'fp16' or 'int8', got {kv_cache!r}")
        _check_no_sliding(model)
        register()
        model.set_attn_implementation(NAME)

        self.model = model
        self.max_len = max_len
        self.num_speculative = num_speculative_tokens
        self.K = num_speculative_tokens + 1
        self.kv_cache = kv_cache
        self.drafter = drafter if drafter is not None else NgramDrafter()
        self.device = model.device

        if kv_cache == "int8":
            self.cache = Int8StaticCache(config=model.config, max_cache_len=max_len)
        else:
            self.cache = StaticCache(config=model.config, max_cache_len=max_len)
        self.cache._speculative_verify = False

        self._tokens_k = torch.zeros((1, self.K), dtype=torch.long, device=self.device)
        self._positions_k = torch.zeros((1, self.K), dtype=torch.long, device=self.device)
        torch._dynamo.mark_static_address(self._tokens_k)
        torch._dynamo.mark_static_address(self._positions_k)

        self._length = 0
        self.last_stats: dict[str, float] = {}
        self._record()

    def _set_cache_len(self, new_len: int) -> None:
        for layer in self.cache.layers:
            layer.cumulative_length.fill_(new_len)
        self._length = new_len

    def _verify_forward(self, tokens_k, positions_k):
        out = self.model(
            input_ids=tokens_k,
            position_ids=positions_k,
            past_key_values=self.cache,
            use_cache=True,
            triton_cache=self.cache,
        )
        return out.logits[0]  # [K, vocab_size]

    @torch.no_grad()
    def _record(self) -> None:
        # Allocate KV buffers eagerly with a 1-token dummy pass
        self.cache._speculative_verify = False
        self.model(
            input_ids=self._tokens_k[:, :1],
            position_ids=self._positions_k[:, :1],
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            triton_cache=self.cache,
        )
        self.cache.reset()

        # Record the K-token verify graph
        self.cache._speculative_verify = True
        self._positions_k.copy_(torch.arange(self.K, device=self.device)[None])
        compiled = torch.compile(self._verify_forward)
        for _ in range(3):
            self.cache.reset()
            compiled(self._tokens_k, self._positions_k)
        self.cache.reset()
        self._verify_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._verify_graph):
            self._verify_logits = compiled(self._tokens_k, self._positions_k)
        self.cache.reset()
        self.cache._speculative_verify = False

    @torch.no_grad()
    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Prefill prompt `[1, L]`, returns `[1, vocab]` logits of the last prompt token."""
        if input_ids.shape[0] != 1:
            raise ValueError("only batch size 1 is supported")
        n = input_ids.shape[1]
        if n + self.K > self.max_len:
            raise ValueError(f"prompt ({n}) + verify width ({self.K}) exceeds max_len ({self.max_len})")
        self.cache.reset()
        self.cache._speculative_verify = False
        self._length = n
        out = self.model(
            input_ids=input_ids,
            position_ids=torch.arange(n, dtype=torch.long, device=input_ids.device)[None],
            past_key_values=self.cache,
            use_cache=True,
            logits_to_keep=1,
            triton_cache=self.cache,
        )
        return out.logits[:, -1]

    @torch.no_grad()
    def verify_step(self, confirmed_token: int, draft_tokens: list[int]) -> tuple[list[int], int]:
        """Verify `[confirmed_token, *draft_tokens]` in one CUDA graph replay.

        Returns `(emitted_tokens, num_accepted_drafts)` where `emitted_tokens` has
        length `num_accepted_drafts + 1` (exact greedy match to target model),
        and rolls back KV cache to the exact accepted prefix in-place.
        """
        if len(draft_tokens) != self.num_speculative:
            raise ValueError(f"expected {self.num_speculative} draft tokens, got {len(draft_tokens)}")
        prefix_len = self._length
        if prefix_len + self.K > self.max_len:
            raise ValueError(f"cache capacity exceeded (len={prefix_len}, K={self.K}, max_len={self.max_len})")

        seq_in = [confirmed_token] + list(draft_tokens)
        self._tokens_k[0].copy_(torch.tensor(seq_in, dtype=torch.long, device=self.device), non_blocking=True)
        self._positions_k[0].copy_(
            torch.arange(prefix_len, prefix_len + self.K, dtype=torch.long, device=self.device),
            non_blocking=True,
        )
        self._verify_graph.replay()
        preds = self._verify_logits.argmax(-1).tolist()

        # Exact greedy verification:
        # preds[0] is target's prediction after confirmed_token (compare with draft_tokens[0])
        # preds[j] is target's prediction after draft_tokens[j-1] (compare with draft_tokens[j])
        accepted = 0
        for j in range(self.num_speculative):
            if preds[j] == draft_tokens[j]:
                accepted += 1
            else:
                break
        emitted = list(draft_tokens[:accepted]) + [preds[accepted]]
        # Keep confirmed_token + accepted draft tokens in KV cache (prefix_len + 1 + accepted).
        # The bonus token preds[accepted] will be fed as `confirmed_token` on the next verify step!
        self._set_cache_len(prefix_len + 1 + accepted)
        return emitted, accepted

    @torch.no_grad()
    def sample_verify_step(
        self,
        confirmed_token: int,
        draft_tokens: list[int],
        draft_probs: list[torch.Tensor] | None = None,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        generator: torch.Generator | None = None,
    ) -> tuple[list[int], int]:
        """Unbiased speculative rejection sampling (Leviathan et al. / Chen et al.).

        If `draft_probs` is None, each draft token is treated as a point-mass proposal
        (q(d_j)=1), which still yields the exact target distribution p(x).
        """
        if len(draft_tokens) != self.num_speculative:
            raise ValueError(f"expected {self.num_speculative} draft tokens, got {len(draft_tokens)}")
        prefix_len = self._length
        if prefix_len + self.K > self.max_len:
            raise ValueError(f"cache capacity exceeded (len={prefix_len}, K={self.K}, max_len={self.max_len})")

        seq_in = [confirmed_token] + list(draft_tokens)
        self._tokens_k[0].copy_(torch.tensor(seq_in, dtype=torch.long, device=self.device), non_blocking=True)
        self._positions_k[0].copy_(
            torch.arange(prefix_len, prefix_len + self.K, dtype=torch.long, device=self.device),
            non_blocking=True,
        )
        self._verify_graph.replay()
        p_all = _logits_to_probs(self._verify_logits, temperature, top_p=top_p, top_k=top_k)  # [K, V]

        accepted = 0
        bonus_tok = None
        for j in range(self.num_speculative):
            d_tok = draft_tokens[j]
            p_j = p_all[j]
            p_d = float(p_j[d_tok].item())
            if draft_probs is None:
                # Point-mass draft q(d_tok) = 1.0 -> accept with prob p(d_tok)
                r = float(torch.rand((), device=self.device, generator=generator).item())
                if r < p_d:
                    accepted += 1
                else:
                    residual = p_j.clone()
                    residual[d_tok] = 0.0
                    s = residual.sum()
                    residual = residual / s if s > 0 else p_j
                    bonus_tok = _sample_categorical(residual, generator=generator)
                    break
            else:
                q_j = draft_probs[j]
                q_d = max(float(q_j[d_tok].item()), 1e-12)
                accept_prob = min(1.0, p_d / q_d)
                r = float(torch.rand((), device=self.device, generator=generator).item())
                if r < accept_prob:
                    accepted += 1
                else:
                    residual = torch.clamp(p_j - q_j, min=0.0)
                    s = residual.sum()
                    residual = residual / s if s > 0 else p_j
                    bonus_tok = _sample_categorical(residual, generator=generator)
                    break

        if bonus_tok is None:
            # All draft tokens accepted: sample bonus token from p_all[num_speculative]
            bonus_tok = _sample_categorical(p_all[self.num_speculative], generator=generator)

        emitted = list(draft_tokens[:accepted]) + [bonus_tok]
        self._set_cache_len(prefix_len + 1 + accepted)
        return emitted, accepted

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        generator: torch.Generator | None = None,
    ):
        """Yield token ids using exact greedy verify (`temperature=0`) or unbiased rejection sampling."""
        first_logits = self.prefill(input_ids)[0]
        if temperature > 0.0:
            first_probs = _logits_to_probs(first_logits, temperature, top_p=top_p, top_k=top_k)
            first_tok = _sample_categorical(first_probs, generator=generator)
        else:
            first_tok = int(first_logits.argmax(-1).item())
        yield first_tok
        if max_new_tokens <= 1 or first_tok == eos_token_id:
            self.last_stats = {"emitted": 1, "verify_steps": 0, "mean_tokens_per_step": 1.0}
            return

        emitted_count = 1
        verify_steps = 0
        total_accepted = 0

        if isinstance(self.drafter, NgramDrafter):
            self.drafter.reset(input_ids[0].tolist() + [first_tok])
        elif isinstance(self.drafter, ModelDrafter):
            self.drafter.reset(input_ids, first_tok)
            self.drafter._confirmed_len = input_ids.shape[1]

        cur_tok = first_tok
        while emitted_count < max_new_tokens:
            if self._length + self.K > self.max_len:
                break
            draft_probs = None
            if temperature > 0.0 and isinstance(self.drafter, ModelDrafter):
                drafts, draft_probs = self.drafter.draft_with_probs(
                    self.num_speculative, temperature, top_p=top_p, top_k=top_k, generator=generator
                )
            elif isinstance(self.drafter, (NgramDrafter, ModelDrafter)):
                drafts = self.drafter.draft(self.num_speculative)
            else:
                drafts = self.drafter(cur_tok, self.num_speculative)

            if temperature > 0.0:
                emitted, accepted = self.sample_verify_step(
                    cur_tok, drafts, draft_probs=draft_probs,
                    temperature=temperature, top_p=top_p, top_k=top_k, generator=generator,
                )
            else:
                emitted, accepted = self.verify_step(cur_tok, drafts)
            verify_steps += 1
            total_accepted += accepted

            if isinstance(self.drafter, NgramDrafter):
                self.drafter.append(emitted)
            elif isinstance(self.drafter, ModelDrafter):
                self.drafter.sync_accepted(accepted + 1, emitted[-1], last_draft=drafts[-1])

            for tok in emitted:
                yield tok
                emitted_count += 1
                if tok == eos_token_id or emitted_count >= max_new_tokens:
                    self.last_stats = {
                        "emitted": emitted_count,
                        "verify_steps": verify_steps,
                        "mean_tokens_per_step": round((emitted_count - 1) / max(1, verify_steps), 3),
                        "acceptance_rate": round(total_accepted / max(1, verify_steps * self.num_speculative), 3),
                    }
                    return
            cur_tok = emitted[-1]

        self.last_stats = {
            "emitted": emitted_count,
            "verify_steps": verify_steps,
            "mean_tokens_per_step": round((emitted_count - 1) / max(1, verify_steps), 3),
            "acceptance_rate": round(total_accepted / max(1, verify_steps * self.num_speculative), 3),
        }
