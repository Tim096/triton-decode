"""Attention for one query token against a long KV cache.

The cache is split along its length into chunks of CHUNK keys. Each chunk
computes its own max, sum of exponentials and weighted values, and a second
kernel combines them into the softmax over the full length. Query heads that
share a KV head are handled together, so every key and value is read once and
nothing is repeated in memory.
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
def _partial(q, k, v, mask, out_max, out_sum, out_v, S, n_chunks, scale,
             G: tl.constexpr, D: tl.constexpr, C: tl.constexpr, DTYPE: tl.constexpr):
    h = tl.program_id(0)  # KV head
    c = tl.program_id(1)  # chunk
    i, d, g = tl.arange(0, C), tl.arange(0, D), tl.arange(0, G)
    pos = c * C + i
    valid = tl.load(mask + pos, mask=pos < S, other=0) != 0
    dst = (h * G + g) * n_chunks + c

    # The grid covers the whole static cache because a CUDA graph cannot change
    # it later. Chunks past the current length only read their mask.
    if tl.max(valid.to(tl.int32), axis=0) == 0:
        tl.store(out_max + dst, tl.full((G,), float("-inf"), tl.float32))
        tl.store(out_sum + dst, tl.zeros((G,), tl.float32))
        tl.store(out_v + dst[:, None] * D + d[None, :], tl.zeros((G, D), tl.float32))
    else:
        src = (h * S + pos[:, None]) * D + d[None, :]
        keys = tl.load(k + src, mask=valid[:, None], other=0.0)
        query = tl.load(q + (h * G + g[:, None]) * D + d[None, :])
        score = tl.dot(query, tl.trans(keys)).to(tl.float32) * scale
        score = tl.where(valid[None, :], score, float("-inf"))
        m = tl.max(score, axis=1)
        p = tl.exp(score - m[:, None])
        values = tl.load(v + src, mask=valid[:, None], other=0.0)
        o = tl.dot(p.to(DTYPE), values).to(tl.float32)
        tl.store(out_max + dst, m)
        tl.store(out_sum + dst, tl.sum(p, axis=1))
        tl.store(out_v + dst[:, None] * D + d[None, :], o)


@triton.jit
def _merge(in_max, in_sum, in_v, out, n_chunks,
           D: tl.constexpr, N: tl.constexpr, DTYPE: tl.constexpr):
    h = tl.program_id(0)  # query head
    c, d = tl.arange(0, N), tl.arange(0, D)
    valid = c < n_chunks
    m = tl.load(in_max + h * n_chunks + c, mask=valid, other=float("-inf"))
    w = tl.exp(m - tl.max(m, axis=0))
    s = tl.load(in_sum + h * n_chunks + c, mask=valid, other=0.0)
    v = tl.load(in_v + (h * n_chunks + c[:, None]) * D + d[None, :],
                mask=valid[:, None], other=0.0)
    out_h = tl.sum(v * w[:, None], axis=0) / tl.sum(s * w, axis=0)
    tl.store(out + h * D + d, out_h.to(DTYPE))


def decode_attention(q, k, v, mask, scale):
    """Attention for batch size 1 and one query token.

    q: [1, H, 1, D], k and v: [1, KV, S, D] with H a multiple of KV, all
    contiguous and fp16 or bf16. mask: bool [1, 1, 1, S], True where attended.
    """
    H, D = q.shape[1], q.shape[3]
    KV, S = k.shape[1], k.shape[2]
    n = (S + CHUNK - 1) // CHUNK
    out = torch.empty_like(q)
    part_max = torch.empty(H * n, dtype=torch.float32, device=q.device)
    part_sum = torch.empty(H * n, dtype=torch.float32, device=q.device)
    part_v = torch.empty(H * n * D, dtype=torch.float32, device=q.device)
    dtype = tl.float16 if q.dtype == torch.float16 else tl.bfloat16
    _partial[(KV, n)](q, k, v, mask, part_max, part_sum, part_v, S, n, scale,
                      G=H // KV, D=D, C=CHUNK, DTYPE=dtype)
    _merge[(H,)](part_max, part_sum, part_v, out, n,
                 D=D, N=triton.next_power_of_2(n), DTYPE=dtype)
    return out


def _supported(q, mask):
    return (q.shape[0] == 1 and q.shape[2] == 1
            and q.dtype in (torch.float16, torch.bfloat16)
            and mask is not None and mask.dtype == torch.bool and mask.shape[1] == 1)


def attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """transformers attention function. Falls back to SDPA for prefill."""
    if not _supported(query, attention_mask):
        return sdpa_attention_forward(module, query, key, value, attention_mask,
                                      dropout, scaling, **kwargs)
    scale = scaling if scaling is not None else query.shape[-1] ** -0.5
    out = decode_attention(query.contiguous(), key, value, attention_mask.contiguous(), scale)
    return out.transpose(1, 2).contiguous(), None


def register():
    """Make `attn_implementation="triton_decode"` available in transformers."""
    AttentionInterface.register(NAME, attention_forward)
    AttentionMaskInterface.register(NAME, sdpa_mask)
