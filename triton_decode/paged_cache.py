"""Paged KV cache, block manager, and Triton paged GQA decode attention."""

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.utils import is_torchdynamo_compiling

from .attention import _merge_causal


class BlockManager:
    """Manages fixed-size physical KV blocks across concurrent sequences."""

    def __init__(self, num_blocks: int, block_size: int = 16):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: list[int] = list(range(num_blocks - 1, -1, -1))
        self.seq_blocks: dict[int, list[int]] = {}
        self.seq_lens: dict[int, int] = {}

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_blocks)

    def _alloc_one(self) -> int:
        if not self.free_blocks:
            raise RuntimeError(
                f"Paged KV pool exhausted (num_blocks={self.num_blocks}, block_size={self.block_size})"
            )
        return self.free_blocks.pop()

    def allocate_seq(self, seq_id: int, num_tokens: int) -> list[int]:
        if seq_id in self.seq_blocks:
            raise ValueError(f"seq_id {seq_id} is already allocated")
        n_blocks = (num_tokens + self.block_size - 1) // self.block_size
        blocks = [self._alloc_one() for _ in range(n_blocks)]
        self.seq_blocks[seq_id] = blocks
        self.seq_lens[seq_id] = num_tokens
        return [
            blocks[pos // self.block_size] * self.block_size + (pos % self.block_size)
            for pos in range(num_tokens)
        ]

    def append_slot(self, seq_id: int) -> int:
        pos = self.seq_lens[seq_id]
        blk_idx = pos // self.block_size
        blk_off = pos % self.block_size
        blocks = self.seq_blocks[seq_id]
        if blk_idx >= len(blocks):
            blocks.append(self._alloc_one())
        self.seq_lens[seq_id] = pos + 1
        return blocks[blk_idx] * self.block_size + blk_off

    def free_seq(self, seq_id: int) -> None:
        blocks = self.seq_blocks.pop(seq_id, None)
        self.seq_lens.pop(seq_id, None)
        if blocks:
            self.free_blocks.extend(reversed(blocks))

    def reset(self) -> None:
        self.free_blocks = list(range(self.num_blocks - 1, -1, -1))
        self.seq_blocks.clear()
        self.seq_lens.clear()


@triton.jit
def _paged_store_fp_kernel(
    k_in, v_in, k_pool, v_pool, slot_mapping,
    stride_kib, stride_kih, stride_kit,
    stride_pb, stride_ph, stride_pt,
    T, BLOCK_SIZE: tl.constexpr, D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.program_id(2)

    slot = tl.load(slot_mapping + b * T + t)
    if slot < 0:
        return
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE
    d = tl.arange(0, D)

    in_off = b * stride_kib + h * stride_kih + t * stride_kit + d
    out_off = blk * stride_pb + h * stride_ph + off * stride_pt + d
    tl.store(k_pool + out_off, tl.load(k_in + in_off))
    tl.store(v_pool + out_off, tl.load(v_in + in_off))


@triton.jit
def _paged_store_int8_kernel(
    k_in, v_in, k_pool, v_pool, k_scales_pool, v_scales_pool, slot_mapping,
    stride_kib, stride_kih, stride_kit,
    stride_pb, stride_ph, stride_pt,
    stride_sb, stride_sh,
    T, BLOCK_SIZE: tl.constexpr, D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.program_id(2)

    slot = tl.load(slot_mapping + b * T + t)
    if slot < 0:
        return
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE
    d = tl.arange(0, D)

    in_off = b * stride_kib + h * stride_kih + t * stride_kit + d
    out_off = blk * stride_pb + h * stride_ph + off * stride_pt + d
    s_off = blk * stride_sb + h * stride_sh + off

    k_val = tl.load(k_in + in_off).to(tl.float32)
    k_scale = tl.maximum(tl.max(tl.abs(k_val), axis=0) / 127.0, 1e-8)
    k_q = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint(k_val / k_scale), 127.0), -127.0).to(tl.int8)
    tl.store(k_pool + out_off, k_q)
    tl.store(k_scales_pool + s_off, k_scale.to(tl.float16))

    v_val = tl.load(v_in + in_off).to(tl.float32)
    v_scale = tl.maximum(tl.max(tl.abs(v_val), axis=0) / 127.0, 1e-8)
    v_q = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint(v_val / v_scale), 127.0), -127.0).to(tl.int8)
    tl.store(v_pool + out_off, v_q)
    tl.store(v_scales_pool + s_off, v_scale.to(tl.float16))


@torch.library.custom_op("triton_decode::paged_store_fp", mutates_args=("k_pool", "v_pool"))
def _paged_store_fp_op(
    k_in: torch.Tensor, v_in: torch.Tensor,
    k_pool: torch.Tensor, v_pool: torch.Tensor, slot_mapping: torch.Tensor,
) -> None:
    B, KV, T, D = k_in.shape
    block_size = k_pool.shape[2]
    _paged_store_fp_kernel[(B, KV, T)](
        k_in, v_in, k_pool, v_pool, slot_mapping,
        k_in.stride(0), k_in.stride(1), k_in.stride(2),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        T, BLOCK_SIZE=block_size, D=D, num_warps=2,
    )


@_paged_store_fp_op.register_fake
def _(k_in, v_in, k_pool, v_pool, slot_mapping):
    return None


@torch.library.custom_op(
    "triton_decode::paged_store_int8",
    mutates_args=("k_pool", "v_pool", "k_scales_pool", "v_scales_pool"),
)
def _paged_store_int8_op(
    k_in: torch.Tensor, v_in: torch.Tensor,
    k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_scales_pool: torch.Tensor, v_scales_pool: torch.Tensor,
    slot_mapping: torch.Tensor,
) -> None:
    B, KV, T, D = k_in.shape
    block_size = k_pool.shape[2]
    _paged_store_int8_kernel[(B, KV, T)](
        k_in, v_in, k_pool, v_pool, k_scales_pool, v_scales_pool, slot_mapping,
        k_in.stride(0), k_in.stride(1), k_in.stride(2),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        k_scales_pool.stride(0), k_scales_pool.stride(1),
        T, BLOCK_SIZE=block_size, D=D, num_warps=2,
    )


@_paged_store_int8_op.register_fake
def _(k_in, v_in, k_pool, v_pool, k_scales_pool, v_scales_pool, slot_mapping):
    return None


@triton.jit
def _paged_partial_fp_kernel(
    q, k_pool, v_pool, block_tables, context_lens, out_max, out_sum, out_v,
    stride_qb, stride_qh,
    stride_pb, stride_ph, stride_pt,
    stride_btb,
    n_splits, scale,
    G: tl.constexpr, D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, BLOCKS_PER_SPLIT: tl.constexpr,
    G_PAD: tl.constexpr, DTYPE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)

    ctx_len = tl.load(context_lens + b)
    split_start_blk = sp * BLOCKS_PER_SPLIT
    if split_start_blk * BLOCK_SIZE >= ctx_len:
        return

    i = tl.arange(0, BLOCK_SIZE)
    d = tl.arange(0, D)
    g = tl.arange(0, G_PAD)
    g_valid = g < G

    q_ptr = q + b * stride_qb + (h * G + g[:, None]) * stride_qh + d[None, :]
    query = tl.load(q_ptr, mask=g_valid[:, None], other=0.0).to(DTYPE)

    m_acc = tl.full((G_PAD,), float("-inf"), dtype=tl.float32)
    s_acc = tl.zeros((G_PAD,), dtype=tl.float32)
    o_acc = tl.zeros((G_PAD, D), dtype=tl.float32)

    bt_base = b * stride_btb
    for k_blk in tl.static_range(0, BLOCKS_PER_SPLIT):
        logical_blk = split_start_blk + k_blk
        tok_start = logical_blk * BLOCK_SIZE
        if tok_start < ctx_len:
            phys_blk = tl.load(block_tables + bt_base + logical_blk)
            pos = tok_start + i
            valid = pos < ctx_len
            kv_off = phys_blk * stride_pb + h * stride_ph + i[:, None] * stride_pt + d[None, :]

            keys = tl.load(k_pool + kv_off, mask=valid[:, None], other=0.0)
            score = tl.dot(query, tl.trans(keys)).to(tl.float32) * scale
            score = tl.where(valid[None, :], score, float("-inf"))
            m_blk = tl.max(score, axis=1)
            m_new = tl.maximum(m_acc, m_blk)
            alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
            p = tl.exp(score - m_new[:, None])

            values = tl.load(v_pool + kv_off, mask=valid[:, None], other=0.0)
            o_blk = tl.dot(p.to(DTYPE), values).to(tl.float32)

            s_acc = s_acc * alpha + tl.sum(p, axis=1)
            o_acc = o_acc * alpha[:, None] + o_blk
            m_acc = m_new

    dst = (b * (tl.num_programs(1) * G) + h * G + g) * n_splits + sp
    tl.store(out_max + dst, m_acc, mask=g_valid)
    tl.store(out_sum + dst, s_acc, mask=g_valid)
    tl.store(out_v + dst[:, None] * D + d[None, :], o_acc, mask=g_valid[:, None])


@triton.jit
def _paged_partial_int8_kernel(
    q, k_pool, v_pool, k_scales_pool, v_scales_pool, block_tables, context_lens,
    out_max, out_sum, out_v,
    stride_qb, stride_qh,
    stride_pb, stride_ph, stride_pt,
    stride_sb, stride_sh,
    stride_btb,
    n_splits, scale,
    G: tl.constexpr, D: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, BLOCKS_PER_SPLIT: tl.constexpr,
    G_PAD: tl.constexpr, DTYPE: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.program_id(2)

    ctx_len = tl.load(context_lens + b)
    split_start_blk = sp * BLOCKS_PER_SPLIT
    if split_start_blk * BLOCK_SIZE >= ctx_len:
        return

    i = tl.arange(0, BLOCK_SIZE)
    d = tl.arange(0, D)
    g = tl.arange(0, G_PAD)
    g_valid = g < G

    q_ptr = q + b * stride_qb + (h * G + g[:, None]) * stride_qh + d[None, :]
    query = tl.load(q_ptr, mask=g_valid[:, None], other=0.0).to(DTYPE)

    m_acc = tl.full((G_PAD,), float("-inf"), dtype=tl.float32)
    s_acc = tl.zeros((G_PAD,), dtype=tl.float32)
    o_acc = tl.zeros((G_PAD, D), dtype=tl.float32)

    bt_base = b * stride_btb
    for k_blk in tl.static_range(0, BLOCKS_PER_SPLIT):
        logical_blk = split_start_blk + k_blk
        tok_start = logical_blk * BLOCK_SIZE
        if tok_start < ctx_len:
            phys_blk = tl.load(block_tables + bt_base + logical_blk)
            pos = tok_start + i
            valid = pos < ctx_len
            kv_off = phys_blk * stride_pb + h * stride_ph + i[:, None] * stride_pt + d[None, :]
            s_off = phys_blk * stride_sb + h * stride_sh + i

            keys_i8 = tl.load(k_pool + kv_off, mask=valid[:, None], other=0)
            ks = tl.load(k_scales_pool + s_off, mask=valid, other=0.0).to(tl.float32) * scale
            score = tl.dot(query, tl.trans(keys_i8.to(DTYPE))).to(tl.float32) * ks[None, :]
            score = tl.where(valid[None, :], score, float("-inf"))
            m_blk = tl.max(score, axis=1)
            m_new = tl.maximum(m_acc, m_blk)
            alpha = tl.where(m_acc == float("-inf"), 0.0, tl.exp(m_acc - m_new))
            p = tl.exp(score - m_new[:, None])

            values_i8 = tl.load(v_pool + kv_off, mask=valid[:, None], other=0)
            vs = tl.load(v_scales_pool + s_off, mask=valid, other=0.0).to(tl.float32)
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


def _choose_paged_blocks_per_split(block_size: int, max_blocks: int) -> int:
    # Keep <= 2-4 blocks per split for block_size=16 so static unrolling stays
    # register-light and fills all SMs even at short contexts (512..2048).
    if block_size == 16:
        return 2
    if block_size == 32:
        return 2
    return 1


@torch.library.custom_op("triton_decode::paged_decode_attention_fp", mutates_args=())
def _paged_decode_attention_fp_op(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    block_tables: torch.Tensor, context_lens: torch.Tensor, scale: float,
) -> torch.Tensor:
    B, H, _, D = q.shape
    KV, block_size = k_pool.shape[1], k_pool.shape[2]
    max_blocks = block_tables.shape[1]
    G = H // KV
    bps = _choose_paged_blocks_per_split(block_size, max_blocks)
    split_len = block_size * bps
    n_splits = (max_blocks + bps - 1) // bps

    out = torch.empty_like(q)
    part_max = torch.empty(B * H * n_splits, dtype=torch.float32, device=q.device)
    part_sum = torch.empty(B * H * n_splits, dtype=torch.float32, device=q.device)
    part_v = torch.empty(B * H * n_splits * D, dtype=torch.float32, device=q.device)
    tl_dtype = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    g_pad = max(16, triton.next_power_of_2(G))

    _paged_partial_fp_kernel[(B, KV, n_splits)](
        q, k_pool, v_pool, block_tables, context_lens, part_max, part_sum, part_v,
        q.stride(0), q.stride(1),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        block_tables.stride(0), n_splits, scale,
        G=G, D=D, BLOCK_SIZE=block_size, BLOCKS_PER_SPLIT=bps,
        G_PAD=g_pad, DTYPE=tl_dtype, num_warps=4, num_stages=2,
    )
    _merge_causal[(B, H)](
        part_max, part_sum, part_v, context_lens, out,
        out.stride(0), out.stride(1), n_splits, B,
        SPLIT_LEN=split_len, D=D, BLOCK_N=32, DTYPE=tl_dtype, num_warps=4,
    )
    return out


@_paged_decode_attention_fp_op.register_fake
def _(q, k_pool, v_pool, block_tables, context_lens, scale):
    return torch.empty_like(q)


@torch.library.custom_op("triton_decode::paged_decode_attention_int8", mutates_args=())
def _paged_decode_attention_int8_op(
    q: torch.Tensor, k_pool: torch.Tensor, v_pool: torch.Tensor,
    k_scales_pool: torch.Tensor, v_scales_pool: torch.Tensor,
    block_tables: torch.Tensor, context_lens: torch.Tensor, scale: float,
) -> torch.Tensor:
    B, H, _, D = q.shape
    KV, block_size = k_pool.shape[1], k_pool.shape[2]
    max_blocks = block_tables.shape[1]
    G = H // KV
    bps = _choose_paged_blocks_per_split(block_size, max_blocks)
    split_len = block_size * bps
    n_splits = (max_blocks + bps - 1) // bps

    out = torch.empty_like(q)
    part_max = torch.empty(B * H * n_splits, dtype=torch.float32, device=q.device)
    part_sum = torch.empty(B * H * n_splits, dtype=torch.float32, device=q.device)
    part_v = torch.empty(B * H * n_splits * D, dtype=torch.float32, device=q.device)
    tl_dtype = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    g_pad = max(16, triton.next_power_of_2(G))

    _paged_partial_int8_kernel[(B, KV, n_splits)](
        q, k_pool, v_pool, k_scales_pool, v_scales_pool, block_tables, context_lens,
        part_max, part_sum, part_v,
        q.stride(0), q.stride(1),
        k_pool.stride(0), k_pool.stride(1), k_pool.stride(2),
        k_scales_pool.stride(0), k_scales_pool.stride(1),
        block_tables.stride(0), n_splits, scale,
        G=G, D=D, BLOCK_SIZE=block_size, BLOCKS_PER_SPLIT=bps,
        G_PAD=g_pad, DTYPE=tl_dtype, num_warps=4, num_stages=2,
    )
    _merge_causal[(B, H)](
        part_max, part_sum, part_v, context_lens, out,
        out.stride(0), out.stride(1), n_splits, B,
        SPLIT_LEN=split_len, D=D, BLOCK_N=32, DTYPE=tl_dtype, num_warps=4,
    )
    return out


@_paged_decode_attention_int8_op.register_fake
def _(q, k_pool, v_pool, k_scales_pool, v_scales_pool, block_tables, context_lens, scale):
    return torch.empty_like(q)


def paged_decode_attention(
    q, k_pool, v_pool, block_tables, context_lens, scale,
    k_scales_pool=None, v_scales_pool=None,
):
    """Batched GQA decode attention over a paged KV pool (FP16/BF16 or INT8)."""
    q_c = q.contiguous()
    if k_scales_pool is not None:
        return _paged_decode_attention_int8_op(
            q_c, k_pool, v_pool, k_scales_pool, v_scales_pool,
            block_tables, context_lens, float(scale),
        )
    return _paged_decode_attention_fp_op(
        q_c, k_pool, v_pool, block_tables, context_lens, float(scale)
    )


class PagedLayer(CacheLayerMixin):
    """One transformer layer's physical KV block pool."""

    is_compileable = True
    is_sliding = False

    def __init__(self, parent: "PagedKVCache", num_blocks: int, block_size: int, kv_dtype: str):
        super().__init__()
        self._parent = parent
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.kv_dtype = kv_dtype
        self.is_initialized = False
        self.k_scales_pool = None
        self.v_scales_pool = None

    def lazy_initialization(self, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        self.dtype, self.device = key_states.dtype, key_states.device
        self.num_heads = key_states.shape[1]
        self.head_dim = key_states.shape[-1]

        pool_dtype = torch.int8 if self.kv_dtype == "int8" else self.dtype
        self.k_pool = torch.zeros(
            (self.num_blocks, self.num_heads, self.block_size, self.head_dim),
            dtype=pool_dtype, device=self.device,
        )
        self.v_pool = torch.zeros(
            (self.num_blocks, self.num_heads, self.block_size, self.head_dim),
            dtype=pool_dtype, device=self.device,
        )
        if self.kv_dtype == "int8":
            self.k_scales_pool = torch.zeros(
                (self.num_blocks, self.num_heads, self.block_size),
                dtype=torch.float16, device=self.device,
            )
            self.v_scales_pool = torch.zeros(
                (self.num_blocks, self.num_heads, self.block_size),
                dtype=torch.float16, device=self.device,
            )
        self.keys = self.k_pool
        self.values = self.v_pool

        if not is_torchdynamo_compiling():
            torch._dynamo.mark_static_address(self.k_pool)
            torch._dynamo.mark_static_address(self.v_pool)
            if self.k_scales_pool is not None:
                torch._dynamo.mark_static_address(self.k_scales_pool)
                torch._dynamo.mark_static_address(self.v_scales_pool)

        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        kv_length = key_states.shape[-2]
        slots = self._parent.prefill_slots if kv_length > 1 else self._parent.slot_mapping
        if self.kv_dtype == "int8":
            _paged_store_int8_op(
                key_states.contiguous(), value_states.contiguous(),
                self.k_pool, self.v_pool, self.k_scales_pool, self.v_scales_pool, slots,
            )
        else:
            _paged_store_fp_op(
                key_states.contiguous(), value_states.contiguous(),
                self.k_pool, self.v_pool, slots,
            )

        if kv_length > 1:
            return key_states, value_states
        return self.k_pool, self.v_pool

    def reset(self) -> None:
        pass

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return (query_length, 0) if query_length > 1 else (1, 0)

    def get_seq_length(self) -> int:
        return 0

    def get_max_length(self) -> int:
        return self._parent.max_seq_len


class PagedKVCache(Cache):
    """Hugging Face Cache backed by a paged block pool and static GPU metadata."""

    _is_paged_kv_cache = True

    def __init__(
        self,
        config,
        max_batch_size: int,
        max_seq_len: int,
        block_size: int = 16,
        num_blocks: int | None = None,
        kv_cache: str = "fp16",
        device: torch.device | str = "cuda",
    ):
        if kv_cache not in ("fp16", "int8"):
            raise ValueError(f"kv_cache must be 'fp16' or 'int8', got {kv_cache!r}")
        if block_size not in (16, 32, 64):
            raise ValueError(f"block_size must be 16, 32, or 64, got {block_size}")
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.max_blocks_per_seq = (max_seq_len + block_size - 1) // block_size
        if num_blocks is None:
            num_blocks = max_batch_size * self.max_blocks_per_seq
        self.num_blocks = num_blocks
        self.kv_cache = kv_cache
        self.device = torch.device(device)
        self.block_manager = BlockManager(num_blocks=num_blocks, block_size=block_size)

        self._full_slot_mapping = torch.full((max_batch_size,), -1, dtype=torch.int32, device=self.device)
        self._full_block_tables = torch.zeros(
            (max_batch_size, self.max_blocks_per_seq), dtype=torch.int32, device=self.device
        )
        self._full_context_lens = torch.zeros((max_batch_size,), dtype=torch.int32, device=self.device)
        for t in (self._full_slot_mapping, self._full_block_tables, self._full_context_lens):
            torch._dynamo.mark_static_address(t)

        self.slot_mapping = self._full_slot_mapping
        self.block_tables = self._full_block_tables
        self.context_lens = self._full_context_lens
        self.prefill_slots = torch.empty(0, dtype=torch.int32, device=self.device)

        text_cfg = config.get_text_config(decoder=True)
        layers = [
            PagedLayer(self, num_blocks=num_blocks, block_size=block_size, kv_dtype=kv_cache)
            for _ in range(text_cfg.num_hidden_layers)
        ]
        super().__init__(layers=layers)

    def bind_bucket(self, batch_size: int) -> None:
        self.slot_mapping = self._full_slot_mapping[:batch_size]
        self.block_tables = self._full_block_tables[:batch_size]
        self.context_lens = self._full_context_lens[:batch_size]


def paged_chunked_prefill_attention(
    query: torch.Tensor,
    layer: "PagedLayer",
    cache: "PagedKVCache",
    scale: float,
) -> torch.Tensor:
    """Exact causal SDPA for a chunked prefill segment attending over paged prefix + chunk.

    query: [1, H, Q, D]; total_len = prefix_len + Q tokens already stored in `layer`
    at physical blocks `cache._prefill_blocks`.
    """
    _, H, Q, D = query.shape
    KV = layer.num_heads
    total_len = cache._prefill_total_len
    prefix_len = total_len - Q
    blks = cache._prefill_blocks  # 1D int64 tensor of physical block ids covering total_len
    k_g = layer.k_pool.index_select(0, blks)  # [nb, KV, B, D]
    v_g = layer.v_pool.index_select(0, blks)
    if layer.kv_dtype == "int8":
        ks_g = layer.k_scales_pool.index_select(0, blks).to(query.dtype)[..., None]
        vs_g = layer.v_scales_pool.index_select(0, blks).to(query.dtype)[..., None]
        k_g = k_g.to(query.dtype) * ks_g
        v_g = v_g.to(query.dtype) * vs_g
    # [nb, KV, B, D] -> [1, KV, nb*B, D] -> slice to total_len
    k_flat = k_g.permute(1, 0, 2, 3).reshape(1, KV, -1, D)[:, :, :total_len, :]
    v_flat = v_g.permute(1, 0, 2, 3).reshape(1, KV, -1, D)[:, :, :total_len, :]
    k_rep = k_flat.repeat_interleave(H // KV, dim=1)
    v_rep = v_flat.repeat_interleave(H // KV, dim=1)

    q_pos = torch.arange(prefix_len, total_len, device=query.device)[:, None]
    k_pos = torch.arange(total_len, device=query.device)[None, :]
    causal_mask = (k_pos <= q_pos)[None, None]
    out = torch.nn.functional.scaled_dot_product_attention(
        query, k_rep, v_rep, attn_mask=causal_mask, scale=scale
    )
    return out
