"""Single-token GQA decode attention in Triton (FP16/BF16, INT8 KV, and Paged KV).

Supports three execution paths:
1. `decode_attention`: arbitrary boolean mask (batch 1, backward-compatible public API).
2. `decode_attention_causal`: contiguous StaticCache with GPU `seq_lens` early-exit
   (zero mask reads and zero DRAM writes for inactive splits, supports batch >= 1).
3. `decode_attention_int8`: per-token, per-KV-head symmetric INT8 KV cache with
   Tensor-Core `tl.dot` and O(C) scale fusion (cuts KV bandwidth roughly in half).
"""

import torch
import triton
import triton.language as tl
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

CHUNK = 64
NAME = "triton_decode"


@triton.jit
def _partial_mask(
    q, k, v, mask, out_max, out_sum, out_v, S, n_chunks, scale,
    G: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
    G_PAD: tl.constexpr, DTYPE: tl.constexpr,
):
    h = tl.program_id(0)
    c = tl.program_id(1)
    i = tl.arange(0, C)
    d = tl.arange(0, D)
    g = tl.arange(0, G_PAD)
    g_valid = g < G
    pos = c * C + i
    valid = tl.load(mask + pos, mask=pos < S, other=0) != 0
    dst = (h * G + g) * n_chunks + c

    if tl.max(valid.to(tl.int32), axis=0) == 0:
        tl.store(out_max + dst, tl.full((G_PAD,), float("-inf"), tl.float32), mask=g_valid)
        tl.store(out_sum + dst, tl.zeros((G_PAD,), tl.float32), mask=g_valid)
        tl.store(out_v + dst[:, None] * D + d[None, :], tl.zeros((G_PAD, D), tl.float32), mask=g_valid[:, None])
    else:
        src = (h * S + pos[:, None]) * D + d[None, :]
        keys = tl.load(k + src, mask=valid[:, None], other=0.0)
        query = tl.load(q + (h * G + g[:, None]) * D + d[None, :], mask=g_valid[:, None], other=0.0)
        score = tl.dot(query, tl.trans(keys)).to(tl.float32) * scale
        score = tl.where(valid[None, :], score, float("-inf"))
        m = tl.max(score, axis=1)
        p = tl.exp(score - m[:, None])
        values = tl.load(v + src, mask=valid[:, None], other=0.0)
        o = tl.dot(p.to(DTYPE), values).to(tl.float32)
        tl.store(out_max + dst, m, mask=g_valid)
        tl.store(out_sum + dst, tl.sum(p, axis=1), mask=g_valid)
        tl.store(out_v + dst[:, None] * D + d[None, :], o, mask=g_valid[:, None])


@triton.jit
def _merge_mask(
    in_max, in_sum, in_v, out, n_chunks,
    D: tl.constexpr, BLOCK_N: tl.constexpr, DTYPE: tl.constexpr,
):
    h = tl.program_id(0)
    d = tl.arange(0, D)
    m_acc = float("-inf")
    s_acc = 0.0
    v_acc = tl.zeros((D,), dtype=tl.float32)

    for c0 in range(0, n_chunks, BLOCK_N):
        c = c0 + tl.arange(0, BLOCK_N)
        valid = c < n_chunks
        m = tl.load(in_max + h * n_chunks + c, mask=valid, other=float("-inf"))
        s = tl.load(in_sum + h * n_chunks + c, mask=valid, other=0.0)
        v = tl.load(in_v + (h * n_chunks + c[:, None]) * D + d[None, :], mask=valid[:, None], other=0.0)
        m_blk = tl.max(m, axis=0)
        m_new = tl.maximum(m_acc, m_blk)
        alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
        w = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_new))
        s_acc = s_acc * alpha + tl.sum(s * w, axis=0)
        v_acc = v_acc * alpha + tl.sum(v * w[:, None], axis=0)
        m_acc = m_new

    out_h = v_acc / s_acc
    tl.store(out + h * D + d, out_h.to(DTYPE))


def decode_attention(q, k, v, mask, scale):
    """Attention for batch size 1 and one query token with an arbitrary bool mask."""
    H, D = q.shape[1], q.shape[3]
    KV, S = k.shape[1], k.shape[2]
    G = H // KV
    n = (S + CHUNK - 1) // CHUNK
    out = torch.empty_like(q)
    part_max = torch.empty(H * n, dtype=torch.float32, device=q.device)
    part_sum = torch.empty(H * n, dtype=torch.float32, device=q.device)
    part_v = torch.empty(H * n * D, dtype=torch.float32, device=q.device)
    dtype = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    g_pad = max(16, triton.next_power_of_2(G))
    _partial_mask[(KV, n)](
        q, k, v, mask, part_max, part_sum, part_v, S, n, scale,
        G=G, D=D, C=CHUNK, G_PAD=g_pad, DTYPE=dtype,
    )
    _merge_mask[(H,)](
        part_max, part_sum, part_v, out, n,
        D=D, BLOCK_N=min(64, max(16, triton.next_power_of_2(n))), DTYPE=dtype,
    )
    return out


@triton.jit
def _partial_causal_fp(
    q, k, v, seq_lens, out_max, out_sum, out_v,
    stride_qb, stride_qh, stride_kb, stride_kh, stride_ks,
    n_splits, scale, n_seqlens,
    G: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr, G_PAD: tl.constexpr, DTYPE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)

    seq_len = tl.load(seq_lens + (0 if n_seqlens == 1 else b))
    split_start = sp * (C * TILES_PER_SPLIT)
    if split_start >= seq_len:
        return

    i = tl.arange(0, C)
    d = tl.arange(0, D)
    g = tl.arange(0, G_PAD)
    g_valid = g < G

    q_ptr = q + b * stride_qb + (h * G + g[:, None]) * stride_qh + d[None, :]
    query = tl.load(q_ptr, mask=g_valid[:, None], other=0.0).to(DTYPE)

    m_acc = tl.full((G_PAD,), float("-inf"), dtype=tl.float32)
    s_acc = tl.zeros((G_PAD,), dtype=tl.float32)
    o_acc = tl.zeros((G_PAD, D), dtype=tl.float32)

    base_kv = b * stride_kb + h * stride_kh

    for t in tl.static_range(0, TILES_PER_SPLIT):
        tile_start = split_start + t * C
        if tile_start < seq_len:
            pos = tile_start + i
            valid = pos < seq_len
            kv_off = base_kv + pos[:, None] * stride_ks + d[None, :]

            keys = tl.load(k + kv_off, mask=valid[:, None], other=0.0)
            score = tl.dot(query, tl.trans(keys)).to(tl.float32) * scale
            score = tl.where(valid[None, :], score, float("-inf"))
            m_blk = tl.max(score, axis=1)
            m_new = tl.maximum(m_acc, m_blk)
            alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
            p = tl.exp(score - m_new[:, None])

            values = tl.load(v + kv_off, mask=valid[:, None], other=0.0)
            o_blk = tl.dot(p.to(DTYPE), values).to(tl.float32)

            s_acc = s_acc * alpha + tl.sum(p, axis=1)
            o_acc = o_acc * alpha[:, None] + o_blk
            m_acc = m_new

    dst = (b * (tl.num_programs(1) * G) + h * G + g) * n_splits + sp
    tl.store(out_max + dst, m_acc, mask=g_valid)
    tl.store(out_sum + dst, s_acc, mask=g_valid)
    tl.store(out_v + dst[:, None] * D + d[None, :], o_acc, mask=g_valid[:, None])


@triton.jit
def _partial_causal_int8(
    q, k, v, k_scales, v_scales, seq_lens, out_max, out_sum, out_v,
    stride_qb, stride_qh, stride_kb, stride_kh, stride_ks,
    stride_sb, stride_sh,
    n_splits, scale, n_seqlens,
    G: tl.constexpr, D: tl.constexpr, C: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr, G_PAD: tl.constexpr, DTYPE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)

    seq_len = tl.load(seq_lens + (0 if n_seqlens == 1 else b))
    split_start = sp * (C * TILES_PER_SPLIT)
    if split_start >= seq_len:
        return

    i = tl.arange(0, C)
    d = tl.arange(0, D)
    g = tl.arange(0, G_PAD)
    g_valid = g < G

    q_ptr = q + b * stride_qb + (h * G + g[:, None]) * stride_qh + d[None, :]
    query = tl.load(q_ptr, mask=g_valid[:, None], other=0.0).to(DTYPE)

    m_acc = tl.full((G_PAD,), float("-inf"), dtype=tl.float32)
    s_acc = tl.zeros((G_PAD,), dtype=tl.float32)
    o_acc = tl.zeros((G_PAD, D), dtype=tl.float32)

    base_kv = b * stride_kb + h * stride_kh
    base_s = b * stride_sb + h * stride_sh

    for t in tl.static_range(0, TILES_PER_SPLIT):
        tile_start = split_start + t * C
        if tile_start < seq_len:
            pos = tile_start + i
            valid = pos < seq_len
            kv_off = base_kv + pos[:, None] * stride_ks + d[None, :]
            s_off = base_s + pos

            keys_i8 = tl.load(k + kv_off, mask=valid[:, None], other=0)
            ks = tl.load(k_scales + s_off, mask=valid, other=0.0).to(tl.float32) * scale
            score = tl.dot(query, tl.trans(keys_i8.to(DTYPE))).to(tl.float32) * ks[None, :]
            score = tl.where(valid[None, :], score, float("-inf"))
            m_blk = tl.max(score, axis=1)
            m_new = tl.maximum(m_acc, m_blk)
            alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
            p = tl.exp(score - m_new[:, None])

            values_i8 = tl.load(v + kv_off, mask=valid[:, None], other=0)
            vs = tl.load(v_scales + s_off, mask=valid, other=0.0).to(tl.float32)
            vs_max = tl.maximum(tl.max(vs, axis=0), 1e-6)
            p_scaled = (p * (vs / vs_max)[None, :]).to(DTYPE)
            o_blk = tl.dot(p_scaled, values_i8.to(DTYPE)).to(tl.float32) * vs_max

            s_acc = s_acc * alpha + tl.sum(p, axis=1)
            o_acc = o_acc * alpha[:, None] + o_blk
            m_acc = m_new

    dst = (b * (tl.num_programs(1) * G) + h * G + g) * n_splits + sp
    tl.store(out_max + dst, m_acc, mask=g_valid)
    tl.store(out_sum + dst, s_acc, mask=g_valid)
    tl.store(out_v + dst[:, None] * D + d[None, :], o_acc, mask=g_valid[:, None])


@triton.jit
def _merge_causal(
    in_max, in_sum, in_v, seq_lens, out,
    stride_ob, stride_oh, n_splits, n_seqlens,
    SPLIT_LEN: tl.constexpr, D: tl.constexpr, BLOCK_N: tl.constexpr, DTYPE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    H = tl.num_programs(1)
    seq_len = tl.load(seq_lens + (0 if n_seqlens == 1 else b))
    n_active = (seq_len + SPLIT_LEN - 1) // SPLIT_LEN

    d = tl.arange(0, D)
    if n_active <= 0:
        tl.store(out + b * stride_ob + h * stride_oh + d, tl.zeros((D,), dtype=DTYPE))
        return

    bh_off = (b * H + h) * n_splits
    m_acc = float("-inf")
    s_acc = 0.0
    v_acc = tl.zeros((D,), dtype=tl.float32)

    for c0 in range(0, n_active, BLOCK_N):
        c = c0 + tl.arange(0, BLOCK_N)
        valid = c < n_active
        m = tl.load(in_max + bh_off + c, mask=valid, other=float("-inf"))
        s = tl.load(in_sum + bh_off + c, mask=valid, other=0.0)
        v = tl.load(in_v + (bh_off + c[:, None]) * D + d[None, :], mask=valid[:, None], other=0.0)
        m_blk = tl.max(m, axis=0)
        m_new = tl.maximum(m_acc, m_blk)
        alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
        w = tl.where(m == float("-inf"), 0.0, tl.exp(m - m_new))
        s_acc = s_acc * alpha + tl.sum(s * w, axis=0)
        v_acc = v_acc * alpha + tl.sum(v * w[:, None], axis=0)
        m_acc = m_new

    out_h = v_acc / s_acc
    tl.store(out + b * stride_ob + h * stride_oh + d, out_h.to(DTYPE))


def _choose_split_config(S: int):
    return (64, 2) if S >= 1024 else (64, 1)


@torch.library.custom_op("triton_decode::decode_attention_causal", mutates_args=())
def _decode_attention_causal_op(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seq_lens: torch.Tensor, scale: float
) -> torch.Tensor:
    B, H, _, D = q.shape
    KV, S = k.shape[1], k.shape[2]
    G = H // KV
    C, tiles = _choose_split_config(S)
    split_len = C * tiles
    n_splits = (S + split_len - 1) // split_len
    seq_lens_1d = seq_lens.reshape(-1)
    n_seqlens = seq_lens_1d.numel()

    out = torch.empty_like(q)
    part_max = torch.empty(B * H * n_splits, dtype=torch.float32, device=q.device)
    part_sum = torch.empty(B * H * n_splits, dtype=torch.float32, device=q.device)
    part_v = torch.empty(B * H * n_splits * D, dtype=torch.float32, device=q.device)
    tl_dtype = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    g_pad = max(16, triton.next_power_of_2(G))

    _partial_causal_fp[(B, KV, n_splits)](
        q, k, v, seq_lens_1d, part_max, part_sum, part_v,
        q.stride(0), q.stride(1), k.stride(0), k.stride(1), k.stride(2),
        n_splits, scale, n_seqlens,
        G=G, D=D, C=C, TILES_PER_SPLIT=tiles, G_PAD=g_pad, DTYPE=tl_dtype,
        num_warps=4, num_stages=2,
    )
    _merge_causal[(B, H)](
        part_max, part_sum, part_v, seq_lens_1d, out,
        out.stride(0), out.stride(1), n_splits, n_seqlens,
        SPLIT_LEN=split_len, D=D, BLOCK_N=32, DTYPE=tl_dtype,
        num_warps=4,
    )
    return out


@_decode_attention_causal_op.register_fake
def _(q, k, v, seq_lens, scale):
    return torch.empty_like(q)


def decode_attention_causal(q, k, v, seq_lens, scale):
    """Causal decode attention with GPU `seq_lens` early-exit (no mask read)."""
    return _decode_attention_causal_op(q.contiguous(), k, v, seq_lens, float(scale))


@torch.library.custom_op("triton_decode::decode_attention_int8", mutates_args=())
def _decode_attention_int8_op(
    q: torch.Tensor,
    k_int8: torch.Tensor,
    v_int8: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    B, H, _, D = q.shape
    KV, S = k_int8.shape[1], k_int8.shape[2]
    G = H // KV
    C, tiles = _choose_split_config(S)
    split_len = C * tiles
    n_splits = (S + split_len - 1) // split_len
    seq_lens_1d = seq_lens.reshape(-1)
    n_seqlens = seq_lens_1d.numel()

    out = torch.empty_like(q)
    part_max = torch.empty(B * H * n_splits, dtype=torch.float32, device=q.device)
    part_sum = torch.empty(B * H * n_splits, dtype=torch.float32, device=q.device)
    part_v = torch.empty(B * H * n_splits * D, dtype=torch.float32, device=q.device)
    tl_dtype = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    g_pad = max(16, triton.next_power_of_2(G))

    _partial_causal_int8[(B, KV, n_splits)](
        q, k_int8, v_int8, k_scales, v_scales, seq_lens_1d, part_max, part_sum, part_v,
        q.stride(0), q.stride(1), k_int8.stride(0), k_int8.stride(1), k_int8.stride(2),
        k_scales.stride(0), k_scales.stride(1),
        n_splits, scale, n_seqlens,
        G=G, D=D, C=C, TILES_PER_SPLIT=tiles, G_PAD=g_pad, DTYPE=tl_dtype,
        num_warps=4, num_stages=2,
    )
    _merge_causal[(B, H)](
        part_max, part_sum, part_v, seq_lens_1d, out,
        out.stride(0), out.stride(1), n_splits, n_seqlens,
        SPLIT_LEN=split_len, D=D, BLOCK_N=32, DTYPE=tl_dtype,
        num_warps=4,
    )
    return out


@_decode_attention_int8_op.register_fake
def _(q, k_int8, v_int8, k_scales, v_scales, seq_lens, scale):
    return torch.empty_like(q)


def decode_attention_int8(q, k_int8, v_int8, k_scales, v_scales, seq_lens, scale):
    """Causal decode attention reading symmetric per-token per-KV-head INT8 KV cache."""
    return _decode_attention_int8_op(
        q.contiguous(), k_int8, v_int8, k_scales, v_scales, seq_lens, float(scale)
    )


def _supported_mask(q, mask):
    return (
        q.shape[0] == 1
        and q.shape[2] == 1
        and q.dtype in (torch.float16, torch.bfloat16)
        and mask is not None
        and mask.dtype == torch.bool
        and mask.shape[1] == 1
    )


def attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """transformers attention function. Dispatches to paged, INT8, or causal FP decode."""
    triton_cache = kwargs.get("triton_cache")
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5

    # Chunked prefill over PagedKVCache (attends to paged prefix + current chunk)
    if (
        triton_cache is not None
        and getattr(triton_cache, "_is_paged_kv_cache", False)
        and getattr(triton_cache, "_paged_chunked_prefill", False)
    ):
        from .paged_cache import paged_chunked_prefill_attention
        layer = triton_cache.layers[module.layer_idx]
        out = paged_chunked_prefill_attention(query, layer, triton_cache, scale)
        return out.transpose(1, 2).contiguous(), None

    # Speculative short-query verify path (1 < K <= 16, batch 1)
    if (
        1 < query.shape[2] <= 16
        and query.shape[0] == 1
        and query.dtype in (torch.float16, torch.bfloat16)
        and triton_cache is not None
        and getattr(triton_cache, "_speculative_verify", False)
    ):
        layer = triton_cache.layers[module.layer_idx]
        from .speculative import verify_attention_causal, verify_attention_int8
        if getattr(triton_cache, "_is_int8_static_cache", False):
            out = verify_attention_int8(
                query, layer.k_int8, layer.v_int8, layer.k_scales, layer.v_scales,
                layer.cumulative_length, scale,
            )
        else:
            out = verify_attention_causal(query, key, value, layer.cumulative_length, scale)
        return out.transpose(1, 2).contiguous(), None

    if query.shape[2] == 1 and query.dtype in (torch.float16, torch.bfloat16) and triton_cache is not None:
        layer = triton_cache.layers[module.layer_idx]
        if getattr(triton_cache, "_is_paged_kv_cache", False):
            from .paged_cache import paged_decode_attention
            out = paged_decode_attention(
                query,
                layer.k_pool,
                layer.v_pool,
                triton_cache.block_tables,
                triton_cache.context_lens,
                scale,
                layer.k_scales_pool,
                layer.v_scales_pool,
            )
            return out.transpose(1, 2).contiguous(), None
        if getattr(triton_cache, "_is_int4_static_cache", False):
            from .int4_cache import decode_attention_int4
            out = decode_attention_int4(
                query,
                layer.k_packed,
                layer.v_packed,
                layer.k_scales,
                layer.k_zeros,
                layer.v_scales,
                layer.v_zeros,
                layer.cumulative_length,
                scale,
            )
            return out.transpose(1, 2).contiguous(), None
        if getattr(triton_cache, "_is_int8_static_cache", False):
            out = decode_attention_int8(
                query,
                layer.k_int8,
                layer.v_int8,
                layer.k_scales,
                layer.v_scales,
                layer.cumulative_length,
                scale,
            )
            return out.transpose(1, 2).contiguous(), None
        if hasattr(layer, "cumulative_length") and query.shape[0] == 1:
            out = decode_attention_causal(query, key, value, layer.cumulative_length, scale)
            return out.transpose(1, 2).contiguous(), None

    if not _supported_mask(query, attention_mask):
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, dropout, scaling, **kwargs
        )
    out = decode_attention(query.contiguous(), key, value, attention_mask.contiguous(), scale)
    return out.transpose(1, 2).contiguous(), None


def register():
    """Make `attn_implementation="triton_decode"` available in transformers."""
    AttentionInterface.register(NAME, attention_forward)
    AttentionMaskInterface.register(NAME, sdpa_mask)
