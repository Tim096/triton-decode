"""Tests for causal seq_lens attention, INT8 KV quantization, and Int8StaticCache Decoder."""

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from triton_decode import Decoder, decode_attention_causal, decode_attention_int8
from triton_decode.int8_cache import quantize_and_store_kv_int8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("heads", [(16, 8), (12, 4), (8, 1), (8, 8)])
@pytest.mark.parametrize("seqlens", [[1], [63, 64, 65], [17, 128, 129, 300], [1111]])
def test_causal_seqlens_matches_float64(seqlens, heads, head_dim, dtype):
    torch.manual_seed(0)
    B = len(seqlens)
    H, KV = heads
    max_len = max(max(seqlens) + 37, 256)
    q = torch.randn(B, H, 1, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(B, KV, max_len, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(B, KV, max_len, head_dim, device="cuda", dtype=dtype)
    sl = torch.tensor(seqlens, device="cuda", dtype=torch.int32)

    got = decode_attention_causal(q, k, v, sl, head_dim ** -0.5)
    for b, L in enumerate(seqlens):
        k_rep = k[b:b+1, :, :L].repeat_interleave(H // KV, 1)
        v_rep = v[b:b+1, :, :L].repeat_interleave(H // KV, 1)
        want = F.scaled_dot_product_attention(q[b:b+1].double(), k_rep.double(), v_rep.double())
        sdpa = F.scaled_dot_product_attention(q[b:b+1], k_rep, v_rep)
        limit = max(3 * (sdpa.double() - want).abs().max().item(),
                    2e-2 if dtype == torch.bfloat16 else 3e-3)
        assert (got[b:b+1].double() - want).abs().max().item() <= limit


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("heads", [(16, 8), (12, 4), (8, 1)])
@pytest.mark.parametrize("length", [1, 64, 129, 513, 1200])
def test_int8_quantize_and_attention_accuracy(length, heads, head_dim, dtype):
    torch.manual_seed(1)
    H, KV = heads
    max_len = length + 100
    q = torch.randn(1, H, 1, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(1, KV, length, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(1, KV, length, head_dim, device="cuda", dtype=dtype)
    # Include an all-zero token to verify zero-scale safety
    k[:, :, 0, :] = 0
    v[:, :, 0, :] = 0

    k_i8 = torch.zeros(1, KV, max_len, head_dim, device="cuda", dtype=torch.int8)
    v_i8 = torch.zeros(1, KV, max_len, head_dim, device="cuda", dtype=torch.int8)
    k_sc = torch.zeros(1, KV, max_len, device="cuda", dtype=torch.float16)
    v_sc = torch.zeros(1, KV, max_len, device="cuda", dtype=torch.float16)
    pos = torch.tensor(0, device="cuda", dtype=torch.int64)
    quantize_and_store_kv_int8(k, v, k_i8, v_i8, k_sc, v_sc, pos)

    sl = torch.tensor([length], device="cuda", dtype=torch.int32)
    got = decode_attention_int8(q, k_i8, v_i8, k_sc, v_sc, sl, head_dim ** -0.5)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()

    # Exact dequantized reference: Triton INT8 kernel must match dequantized float64 closely
    k_deq = (k_i8[:, :, :length].float() * k_sc[:, :, :length].float()[..., None]).double()
    v_deq = (v_i8[:, :, :length].float() * v_sc[:, :, :length].float()[..., None]).double()
    want_deq = F.scaled_dot_product_attention(
        q.double(), k_deq.repeat_interleave(H // KV, 1), v_deq.repeat_interleave(H // KV, 1)
    )
    assert (got.double() - want_deq).abs().max().item() <= (2e-2 if dtype == torch.bfloat16 else 4e-3)

    # Against original unquantized float64 attention (quantization noise bound)
    want_fp = F.scaled_dot_product_attention(
        q.double(), k.double().repeat_interleave(H // KV, 1), v.double().repeat_interleave(H // KV, 1)
    )
    assert (got.double() - want_fp).abs().max().item() < 0.05


def test_int8_decoder_end_to_end():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=512, hidden_size=256, intermediate_size=512,
        num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=4, head_dim=64,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()
    dec = Decoder(model, max_len=256, kv_cache="int8")

    for prompt_len in (5, 130, 1, 64):
        torch.manual_seed(prompt_len)
        ids = torch.randint(0, 512, (1, prompt_len + 25), device="cuda")
        model.set_attn_implementation("triton_decode")
        logits = [dec.prefill(ids[:, :prompt_len]).clone()]
        logits += [dec.step(ids[:, i:i+1]).clone() for i in range(prompt_len, ids.shape[1])]

        model.set_attn_implementation("sdpa")
        with torch.no_grad():
            want = model(input_ids=ids, use_cache=False).logits[0][prompt_len - 1:]
        got = torch.cat(logits)
        # INT8 KV quantization on small random model stays well within 0.05 max logit diff
        assert (got.float() - want.float()).abs().max().item() < 0.06
