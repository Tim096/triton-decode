"""Per-token, per-KV-head symmetric INT8 StaticCache for Hugging Face models."""

import torch
import triton
import triton.language as tl
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.utils import is_torchdynamo_compiling


@triton.jit
def _quantize_store_int8_kernel(
    k_in, v_in, k_cache, v_cache, k_scales, v_scales, start_pos_ptr,
    stride_kib, stride_kih, stride_kit,
    stride_kcb, stride_kch, stride_kct,
    stride_sb, stride_sh,
    T, D: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    t = tl.program_id(2)

    start_pos = tl.load(start_pos_ptr)
    dst_t = start_pos + t
    d = tl.arange(0, D)

    in_off = b * stride_kib + h * stride_kih + t * stride_kit + d
    out_off = b * stride_kcb + h * stride_kch + dst_t * stride_kct + d
    s_off = b * stride_sb + h * stride_sh + dst_t

    k_val = tl.load(k_in + in_off).to(tl.float32)
    k_scale = tl.maximum(tl.max(tl.abs(k_val), axis=0) / 127.0, 1e-8)
    k_q = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint(k_val / k_scale), 127.0), -127.0).to(tl.int8)
    tl.store(k_cache + out_off, k_q)
    tl.store(k_scales + s_off, k_scale.to(tl.float16))

    v_val = tl.load(v_in + in_off).to(tl.float32)
    v_scale = tl.maximum(tl.max(tl.abs(v_val), axis=0) / 127.0, 1e-8)
    v_q = tl.maximum(tl.minimum(tl.extra.cuda.libdevice.rint(v_val / v_scale), 127.0), -127.0).to(tl.int8)
    tl.store(v_cache + out_off, v_q)
    tl.store(v_scales + s_off, v_scale.to(tl.float16))


@torch.library.custom_op(
    "triton_decode::quantize_store_int8",
    mutates_args=("k_cache", "v_cache", "k_scales", "v_scales"),
)
def _quantize_store_int8_op(
    k_in: torch.Tensor, v_in: torch.Tensor,
    k_cache: torch.Tensor, v_cache: torch.Tensor,
    k_scales: torch.Tensor, v_scales: torch.Tensor,
    start_pos: torch.Tensor,
) -> None:
    B, KV, T, D = k_in.shape
    _quantize_store_int8_kernel[(B, KV, T)](
        k_in, v_in, k_cache, v_cache, k_scales, v_scales, start_pos,
        k_in.stride(0), k_in.stride(1), k_in.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
        k_scales.stride(0), k_scales.stride(1),
        T, D=D, num_warps=2,
    )


@_quantize_store_int8_op.register_fake
def _(k_in, v_in, k_cache, v_cache, k_scales, v_scales, start_pos):
    return None


def quantize_and_store_kv_int8(k_in, v_in, k_cache, v_cache, k_scales, v_scales, start_pos):
    """Fused quantize-and-store of [B, KV, T, D] K/V tensors into INT8 cache."""
    _quantize_store_int8_op(
        k_in.contiguous(), v_in.contiguous(), k_cache, v_cache, k_scales, v_scales, start_pos
    )


class Int8StaticLayer(CacheLayerMixin):
    """Static KV cache layer storing int8 keys/values + fp16 per-token scales."""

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

        self.k_int8 = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.head_dim),
            dtype=torch.int8, device=self.device,
        )
        self.v_int8 = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len, self.head_dim),
            dtype=torch.int8, device=self.device,
        )
        self.k_scales = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len),
            dtype=torch.float16, device=self.device,
        )
        self.v_scales = torch.zeros(
            (self.batch_size, self.num_heads, self.max_cache_len),
            dtype=torch.float16, device=self.device,
        )
        self.keys = self.k_int8
        self.values = self.v_int8
        self.cumulative_length = self.cumulative_length.to(self.device)

        if not is_torchdynamo_compiling():
            for t in (self.k_int8, self.v_int8, self.k_scales, self.v_scales, self.cumulative_length):
                torch._dynamo.mark_static_address(t)

        self.is_initialized = True

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, *args, **kwargs):
        if not self.is_initialized:
            self.lazy_initialization(key_states, value_states)

        kv_length = key_states.shape[-2]
        quantize_and_store_kv_int8(
            key_states, value_states,
            self.k_int8, self.v_int8, self.k_scales, self.v_scales,
            self.cumulative_length,
        )
        self.cumulative_length.add_(kv_length)

        if kv_length > 1:
            return key_states, value_states
        return self.k_int8, self.v_int8

    def reset(self) -> None:
        if self.is_initialized:
            self.cumulative_length.zero_()

    def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
        return (query_length, 0) if query_length > 1 else (1, 0)

    def get_seq_length(self) -> int:
        return self.cumulative_length if self.is_initialized else 0

    def get_max_length(self) -> int:
        return self.max_cache_len


class Int8StaticCache(Cache):
    """Hugging Face Cache storing per-token per-KV-head symmetric INT8 K/V."""

    _is_int8_static_cache = True

    def __init__(self, config, max_cache_len: int):
        text_cfg = config.get_text_config(decoder=True)
        layers = [Int8StaticLayer(max_cache_len=max_cache_len) for _ in range(text_cfg.num_hidden_layers)]
        super().__init__(layers=layers)
