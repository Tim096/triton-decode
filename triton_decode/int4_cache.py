"""Per-token, group-wise (group_size=32) asymmetric 4-bit (uint4) StaticCache and Triton attention.

Why group_size=32 instead of per-token group_size=128?
Real LLMs (e.g. Qwen3-1.7B Layer 0 Keys) exhibit extreme channel outliers (absmax ~394)
that collapse naive per-token 4-bit quantization across all 128 dims into gibberish.
Splitting head_dim into groups of 32 isolates outliers to their local group while
keeping each half-group at 16 elements — the exact native Tensor-Core K-tile width:
  packed[..., g, j] = q[g*32 + j] | (q[g*32 + 16 + j] << 4)   for j in 0..15
Storage at head_dim=128: 64 B packed + 16 B fp16 (scale, zero) = 80 B/token/head
(3.20x compression vs FP16, 68.75% smaller KV cache).
"""

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.utils import is_torchdynamo_compiling

from .attention import _choose_split_config, _merge_causal

GROUP_SIZE = 32
HALF_GROUP = GROUP_SIZE // 2  # 16 (native Tensor-Core K-tile)


@triton.jit
def _quantize_store_int4_g32_kernel(
    k_in, v_in,
    k_packed, v_packed,
    k_scales, k_zeros, v_scales, v_zeros,
    start_pos_ptr,
    stride_kib, stride_kih, stride_kit,
    stride_kpb, stride_kph, stride_kpt, stride_kpg,
    stride_sb, stride_sh, stride_st,
    T, NG: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.program_id(2)

    start_pos = tl.load(start_pos_ptr)
    dst_t = start_pos + t
    j = tl.arange(0, 16)

    in_base = b * stride_kib + h * stride_kih + t * stride_kit
    kp_base = b * stride_kpb + h * stride_kph + dst_t * stride_kpt
    s_base = b * stride_sb + h * stride_sh + dst_t * stride_st

    for g in tl.static_range(0, NG):
        dim_off = g * 32
        out_off = kp_base + g * stride_kpg + j
        s_off = s_base + g

        k_lo = tl.load(k_in + in_base + dim_off + j).to(tl.float32)
        k_hi = tl.load(k_in + in_base + dim_off + 16 + j).to(tl.float32)
        k_min = tl.minimum(tl.min(k_lo, axis=0), tl.min(k_hi, axis=0))
        k_max = tl.maximum(tl.max(k_lo, axis=0), tl.max(k_hi, axis=0))
        k_scale = tl.maximum((k_max - k_min) / 15.0, 1e-8)
        kq_lo = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint((k_lo - k_min) / k_scale), 15.0), 0.0).to(tl.uint8)
        kq_hi = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint((k_hi - k_min) / k_scale), 15.0), 0.0).to(tl.uint8)
        tl.store(k_packed + out_off, kq_lo | (kq_hi << 4))
        tl.store(k_scales + s_off, k_scale.to(tl.float16))
        tl.store(k_zeros + s_off, k_min.to(tl.float16))

        v_lo = tl.load(v_in + in_base + dim_off + j).to(tl.float32)
        v_hi = tl.load(v_in + in_base + dim_off + 16 + j).to(tl.float32)
        v_min = tl.minimum(tl.min(v_lo, axis=0), tl.min(v_hi, axis=0))
        v_max = tl.maximum(tl.max(v_lo, axis=0), tl.max(v_hi, axis=0))
        v_scale = tl.maximum((v_max - v_min) / 15.0, 1e-8)
        vq_lo = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint((v_lo - v_min) / v_scale), 15.0), 0.0).to(tl.uint8)
        vq_hi = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint((v_hi - v_min) / v_scale), 15.0), 0.0).to(tl.uint8)
        tl.store(v_packed + out_off, vq_lo | (vq_hi << 4))
        tl.store(v_scales + s_off, v_scale.to(tl.float16))
        tl.store(v_zeros + s_off, v_min.to(tl.float16))


@torch.library.custom_op(
    "triton_decode::quantize_store_int4",
    mutates_args=("k_packed", "v_packed", "k_scales", "k_zeros", "v_scales", "v_zeros"),
)
def _quantize_store_int4_op(
    k_in: torch.Tensor, v_in: torch.Tensor,
    k_packed: torch.Tensor, v_packed: torch.Tensor,
    k_scales: torch.Tensor, k_zeros: torch.Tensor,
    v_scales: torch.Tensor, v_zeros: torch.Tensor,
    start_pos: torch.Tensor,
) -> None:
    B, KV, T, D = k_in.shape
    assert D % GROUP_SIZE == 0, f"head_dim must be a multiple of {GROUP_SIZE}, got {D}"
    NG = D // GROUP_SIZE
    _quantize_store_int4_g32_kernel[(B, KV, T)](
        k_in, v_in, k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros, start_pos,
        k_in.stride(0), k_in.stride(1), k_in.stride(2),
        k_packed.stride(0), k_packed.stride(1), k_packed.stride(2), k_packed.stride(3),
        k_scales.stride(0), k_scales.stride(1), k_scales.stride(2),
        T, NG=NG, num_warps=2,
    )


@_quantize_store_int4_op.register_fake
def _(k_in, v_in, k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros, start_pos):
    return None


def quantize_and_store_kv_int4(
    k_in, v_in, k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros, start_pos
):
    """Fused quantize-and-pack of [B, KV, T, D] K/V into group_size=32 uint4 cache."""
    _quantize_store_int4_op(
        k_in.contiguous(), v_in.contiguous(),
        k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros, start_pos,
    )


@triton.jit
def _partial_causal_int4_g32(
    q, k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros, seq_lens,
    out_max, out_sum, out_v,
    stride_qb, stride_qh,
    stride_kpb, stride_kph, stride_kps, stride_kpg,
    stride_sb, stride_sh, stride_ss,
    n_splits, scale, n_seqlens,
    G: tl.constexpr, NG: tl.constexpr, C: tl.constexpr,
    TILES_PER_SPLIT: tl.constexpr, G_PAD: tl.constexpr, DTYPE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)

    seq_len = tl.load(seq_lens + (0 if n_seqlens == 1 else b))
    split_start = sp * (C * TILES_PER_SPLIT)
    if split_start >= seq_len:
        return

    HALF_D: tl.constexpr = NG * 16
    D: tl.constexpr = NG * 32
    i = tl.arange(0, C)
    j = tl.arange(0, HALF_D)
    gr_idx = tl.arange(0, NG)
    g = tl.arange(0, G_PAD)
    g_valid = g < G

    # Map packed half-dim index j (0..HALF_D-1) to original dim: group*32 + (j%16)
    dim_lo = (j // 16) * 32 + (j % 16)
    dim_hi = dim_lo + 16

    q_base = b * stride_qb + (h * G + g[:, None]) * stride_qh
    q_lo = tl.load(q + q_base + dim_lo[None, :], mask=g_valid[:, None], other=0.0).to(DTYPE)
    q_hi = tl.load(q + q_base + dim_hi[None, :], mask=g_valid[:, None], other=0.0).to(DTYPE)

    base_kp = b * stride_kpb + h * stride_kph
    base_s = b * stride_sb + h * stride_sh

    m_acc = tl.full((G_PAD,), float("-inf"), dtype=tl.float32)
    s_acc = tl.zeros((G_PAD,), dtype=tl.float32)
    o_lo_acc = tl.zeros((G_PAD, HALF_D), dtype=tl.float32)
    o_hi_acc = tl.zeros((G_PAD, HALF_D), dtype=tl.float32)

    for t in tl.static_range(0, TILES_PER_SPLIT):
        tile_start = split_start + t * C
        if tile_start < seq_len:
            pos = tile_start + i
            valid = pos < seq_len

            # Single coalesced [C, HALF_D] byte load (64B/row for D=128)
            kp_off = base_kp + pos[:, None] * stride_kps + j[None, :]
            s_off = base_s + pos[:, None] * stride_ss + gr_idx[None, :]

            kp = tl.load(k_packed + kp_off, mask=valid[:, None], other=0)
            ks = tl.load(k_scales + s_off, mask=valid[:, None], other=0.0).to(DTYPE)
            kz = tl.load(k_zeros + s_off, mask=valid[:, None], other=0.0).to(DTYPE)

            k_lo = ((kp & 0x0F).to(DTYPE).reshape(C, NG, 16) * ks[:, :, None] + kz[:, :, None]).reshape(C, HALF_D)
            k_hi = (((kp >> 4) & 0x0F).to(DTYPE).reshape(C, NG, 16) * ks[:, :, None] + kz[:, :, None]).reshape(C, HALF_D)

            score = (
                tl.dot(q_lo, tl.trans(k_lo)).to(tl.float32)
                + tl.dot(q_hi, tl.trans(k_hi)).to(tl.float32)
            ) * scale
            score = tl.where(valid[None, :], score, float("-inf"))

            m_blk = tl.max(score, axis=1)
            m_new = tl.maximum(m_acc, m_blk)
            alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
            p = tl.exp(score - m_new[:, None])
            p_cast = p.to(DTYPE)

            vp = tl.load(v_packed + kp_off, mask=valid[:, None], other=0)
            vs = tl.load(v_scales + s_off, mask=valid[:, None], other=0.0).to(DTYPE)
            vz = tl.load(v_zeros + s_off, mask=valid[:, None], other=0.0).to(DTYPE)

            v_lo = ((vp & 0x0F).to(DTYPE).reshape(C, NG, 16) * vs[:, :, None] + vz[:, :, None]).reshape(C, HALF_D)
            v_hi = (((vp >> 4) & 0x0F).to(DTYPE).reshape(C, NG, 16) * vs[:, :, None] + vz[:, :, None]).reshape(C, HALF_D)

            o_lo_blk = tl.dot(p_cast, v_lo).to(tl.float32)
            o_hi_blk = tl.dot(p_cast, v_hi).to(tl.float32)

            s_acc = s_acc * alpha + tl.sum(p, axis=1)
            o_lo_acc = o_lo_acc * alpha[:, None] + o_lo_blk
            o_hi_acc = o_hi_acc * alpha[:, None] + o_hi_blk
            m_acc = m_new

    dst = (b * (tl.num_programs(1) * G) + h * G + g) * n_splits + sp
    tl.store(out_max + dst, m_acc, mask=g_valid)
    tl.store(out_sum + dst, s_acc, mask=g_valid)
    out_base = dst[:, None] * D
    tl.store(out_v + out_base + dim_lo[None, :], o_lo_acc, mask=g_valid[:, None])
    tl.store(out_v + out_base + dim_hi[None, :], o_hi_acc, mask=g_valid[:, None])


@torch.library.custom_op("triton_decode::decode_attention_int4", mutates_args=())
def _decode_attention_int4_op(
    q: torch.Tensor,
    k_packed: torch.Tensor, v_packed: torch.Tensor,
    k_scales: torch.Tensor, k_zeros: torch.Tensor,
    v_scales: torch.Tensor, v_zeros: torch.Tensor,
    seq_lens: torch.Tensor, scale: float,
) -> torch.Tensor:
    B, H, _, D = q.shape
    KV, S = k_packed.shape[1], k_packed.shape[2]
    NG = D // GROUP_SIZE
    assert NG in (1, 2, 3, 4), f"head_dim {D} (NG={NG}) not supported (expected 32, 64, 96, or 128)"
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

    _partial_causal_int4_g32[(B, KV, n_splits)](
        q, k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros, seq_lens_1d,
        part_max, part_sum, part_v,
        q.stride(0), q.stride(1),
        k_packed.stride(0), k_packed.stride(1), k_packed.stride(2), k_packed.stride(3),
        k_scales.stride(0), k_scales.stride(1), k_scales.stride(2),
        n_splits, scale, n_seqlens,
        G=G, NG=NG, C=C, TILES_PER_SPLIT=tiles, G_PAD=g_pad, DTYPE=tl_dtype,
        num_warps=4, num_stages=2,
    )
    _merge_causal[(B, H)](
        part_max, part_sum, part_v, seq_lens_1d, out,
        out.stride(0), out.stride(1), n_splits, n_seqlens,
        SPLIT_LEN=split_len, D=D, BLOCK_N=32, DTYPE=tl_dtype,
        num_warps=4,
    )
    return out


@_decode_attention_int4_op.register_fake
def _(q, k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros, seq_lens, scale):
    return torch.empty_like(q)


def decode_attention_int4(
    q, k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros, seq_lens, scale
):
    """Causal decode attention reading group_size=32 packed asymmetric uint4 KV cache."""
    return _decode_attention_int4_op(
        q.contiguous(), k_packed, v_packed, k_scales, k_zeros, v_scales, v_zeros,
        seq_lens, float(scale),
    )


class Int4StaticLayer(CacheLayerMixin):
    """Static KV cache layer storing group_size=32 packed uint4 K/V + fp16 scales & zero-points."""

    is_compileable = True
    is_sliding = False

    def __init__(self, max_cache_len: int):
        super().__init__()
        self.max_cache_len = max_cache_len
        self.cumulative_length = torch.tensor(0, dtype=torch.int64)
        self.is_initialized = False

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.batch_size, self.num_heads = key_states.shape[:2]
        self.head_dim = key_states.shape[-1]
        if self.head_dim % GROUP_SIZE != 0 or self.head_dim // GROUP_SIZE > 4:
            raise ValueError(f"Int4StaticCache requires head_dim in {{32, 64, 96, 128}}, got {self.head_dim}")
        ng = self.head_dim // GROUP_SIZE

        self.k_packed = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, ng, HALF_GROUP),
            dtype=torch.uint8, device=self.device,
        )
        self.v_packed = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, ng, HALF_GROUP),
            dtype=torch.uint8, device=self.device,
        )
        self.k_scales = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, ng), dtype=torch.float16, device=self.device
        )
        self.k_zeros = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, ng), dtype=torch.float16, device=self.device
        )
        self.v_scales = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, ng), dtype=torch.float16, device=self.device
        )
        self.v_zeros = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, ng), dtype=torch.float16, device=self.device
        )
        self.keys = self.k_packed
        self.values = self.v_packed
        self.cumulative_length = self.cumulative_length.to(self.device)

        if not is_torchdynamo_compiling():
            for t in (
                self.k_packed, self.v_packed, self.k_scales, self.k_zeros,
                self.v_scales, self.v_zeros, self.cumulative_length,
            ):
                torch._dynamo.mark_static_address(t)

        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        kv_length = key_states.shape[-2]
        quantize_and_store_kv_int4(
            key_states, value_states,
            self.k_packed, self.v_packed,
            self.k_scales, self.k_zeros, self.v_scales, self.v_zeros,
            self.cumulative_length,
        )
        self.cumulative_length.add_(kv_length)

        if kv_length > 1:
            return key_states, value_states
        return self.k_packed, self.v_packed

    def reset(self) -> None:
        if self.is_initialized:
            self.cumulative_length.zero_()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return (query_length, 0) if query_length > 1 else (1, 0)

    def get_seq_length(self) -> int:
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.max_cache_len


class Int4StaticCache(Cache):
    """Hugging Face Cache storing group_size=32 asymmetric packed uint4 K/V."""

    _is_int4_static_cache = True

    def __init__(self, config, max_cache_len: int):
        text_cfg = config.get_text_config(decoder=True)
        layers = [Int4StaticLayer(max_cache_len=max_cache_len) for _ in range(text_cfg.num_hidden_layers)]
        super().__init__(layers=layers)
