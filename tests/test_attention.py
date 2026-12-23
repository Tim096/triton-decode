import pytest
import torch
import torch.nn.functional as F

from triton_decode import decode_attention

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("masking", ["none", "right", "left", "holes"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("heads", [(16, 8), (32, 8), (12, 12), (8, 1)])
@pytest.mark.parametrize("length", [1, 63, 64, 65, 200, 1111])
def test_matches_float64(length, heads, head_dim, dtype, masking):
    torch.manual_seed(0)
    H, KV = heads

    def rand(*shape):
        return torch.randn(*shape, device="cuda").to(dtype)

    q, k, v = rand(1, H, 1, head_dim), rand(1, KV, length, head_dim), rand(1, KV, length, head_dim)
    mask = torch.ones(length, dtype=torch.bool, device="cuda")
    if masking == "right":
        mask[length // 2 + 1:] = False
    elif masking == "left":
        mask[:length // 2] = False
    elif masking == "holes":
        mask[1::3] = False
    mask = mask[None, None, None]

    k_rep, v_rep = (x.repeat_interleave(H // KV, 1) for x in (k, v))
    want = F.scaled_dot_product_attention(q.double(), k_rep.double(), v_rep.double(), attn_mask=mask)
    sdpa = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)
    got = decode_attention(q, k, v, mask, head_dim ** -0.5)

    # As accurate as SDPA in the same dtype, up to a small factor.
    limit = max(3 * (sdpa.double() - want).abs().max().item(),
                2e-2 if dtype == torch.bfloat16 else 3e-3)
    assert (got.double() - want).abs().max().item() <= limit
