"""Tests for Q_len=K split-KV verify kernels and lossless SpeculativeDecoder."""

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from triton_decode import (
    Decoder,
    ModelDrafter,
    NgramDrafter,
    SpeculativeDecoder,
    verify_attention_causal,
    verify_attention_int8,
)
from triton_decode.int8_cache import quantize_and_store_kv_int8

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _ref_causal_verify_sdpa(q, k, v, total_len):
    """Exact float64 causal attention for q: [1, H, K, D] against k/v[:, :, :total_len]."""
    _, H, K, D = q.shape
    KV = k.shape[1]
    k_act = k[:, :, :total_len].repeat_interleave(H // KV, 1).double()
    v_act = v[:, :, :total_len].repeat_interleave(H // KV, 1).double()
    prefix_len = total_len - K
    q_pos = torch.arange(prefix_len, total_len, device=q.device)[:, None]
    k_pos = torch.arange(total_len, device=q.device)[None, :]
    mask = (k_pos <= q_pos)[None, None]
    return F.scaled_dot_product_attention(q.double(), k_act, v_act, attn_mask=mask)


@pytest.mark.parametrize("kv_mode", ["fp16", "int8"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("K", [2, 4, 5, 8])
@pytest.mark.parametrize("heads", [(16, 8), (12, 4), (8, 1)])
@pytest.mark.parametrize("prefix_len", [1, 61, 64, 126, 260, 1100])
def test_verify_attention_matches_float64(kv_mode, dtype, K, heads, prefix_len):
    torch.manual_seed(7)
    H, KV = heads
    D = 64
    total_len = prefix_len + K
    max_len = total_len + 64
    q = torch.randn(1, H, K, D, device="cuda", dtype=dtype)
    k = torch.randn(1, KV, max_len, D, device="cuda", dtype=dtype)
    v = torch.randn(1, KV, max_len, D, device="cuda", dtype=dtype)
    tl_tensor = torch.tensor([total_len], device="cuda", dtype=torch.int32)

    want = _ref_causal_verify_sdpa(q, k, v, total_len)

    if kv_mode == "fp16":
        got = verify_attention_causal(q, k, v, tl_tensor, D ** -0.5)
        tol = 2e-2 if dtype == torch.bfloat16 else 4e-3
    else:
        k_i8 = torch.zeros(1, KV, max_len, D, device="cuda", dtype=torch.int8)
        v_i8 = torch.zeros(1, KV, max_len, D, device="cuda", dtype=torch.int8)
        k_sc = torch.zeros(1, KV, max_len, device="cuda", dtype=torch.float16)
        v_sc = torch.zeros(1, KV, max_len, device="cuda", dtype=torch.float16)
        quantize_and_store_kv_int8(
            k[:, :, :total_len], v[:, :, :total_len],
            k_i8, v_i8, k_sc, v_sc, torch.tensor(0, device="cuda", dtype=torch.int64),
        )
        got = verify_attention_int8(q, k_i8, v_i8, k_sc, v_sc, tl_tensor, D ** -0.5)
        tol = 0.05

    assert not torch.isnan(got).any()
    assert (got.double() - want).abs().max().item() <= tol


@pytest.mark.parametrize("kv_cache", ["fp16", "int8"])
@pytest.mark.parametrize("drafter_kind", ["oracle", "wrong", "mixed", "ngram", "model"])
def test_speculative_decoder_lossless_greedy(kv_cache, drafter_kind):
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=64,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()
    prompt = torch.randint(0, 256, (1, 37), device="cuda")
    max_new = 24
    num_spec = 4

    # Reference greedy output from standard Decoder with the same kv_cache mode
    ref_dec = Decoder(model, max_len=256, kv_cache=kv_cache)
    want_tokens = list(ref_dec.generate(prompt, max_new_tokens=max_new))

    # Build drafter under test
    if drafter_kind == "oracle":
        # Always proposes the exact ground-truth next tokens (100% acceptance!)
        pos_state = {"idx": 1}
        def drafter(_cur, k):
            i = pos_state["idx"]
            out = [want_tokens[min(i + j, len(want_tokens) - 1)] for j in range(k)]
            pos_state["idx"] = min(i + k + 1, len(want_tokens))
            return out
    elif drafter_kind == "wrong":
        # Always proposes guaranteed-wrong tokens (0% acceptance -> tests full rollback!)
        def drafter(cur, k):
            return [(cur + 17 + j) % 256 for j in range(k)]
    elif drafter_kind == "mixed":
        # Alternates 2 right + 2 wrong tokens (partial acceptance + partial rollback)
        step_state = {"pos": 1}
        def drafter(_cur, k):
            i = step_state["pos"]
            out = []
            for j in range(k):
                if j < 2 and i + j < len(want_tokens):
                    out.append(want_tokens[i + j])
                else:
                    out.append((want_tokens[min(i + j, len(want_tokens) - 1)] + 1) % 256)
            step_state["pos"] = min(i + 3, len(want_tokens))
            return out
    elif drafter_kind == "ngram":
        drafter = NgramDrafter(max_ngram=4, min_ngram=2)
    else:
        # Use a separate small draft model (same vocab, 1 layer)
        torch.manual_seed(99)
        dcfg = Qwen3Config(
            vocab_size=256, hidden_size=64, intermediate_size=128,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        )
        dmodel = Qwen3ForCausalLM(dcfg).to("cuda", torch.float16).eval()
        drafter = ModelDrafter(dmodel, max_len=256, kv_cache="fp16")

    spec = SpeculativeDecoder(
        model, max_len=256, num_speculative_tokens=num_spec, kv_cache=kv_cache, drafter=drafter
    )
    got_tokens = list(spec.generate(prompt, max_new_tokens=max_new))

    assert got_tokens == want_tokens, f"Mismatch for {kv_cache}/{drafter_kind}: {got_tokens} vs {want_tokens}"
    if drafter_kind == "oracle":
        assert spec.last_stats["acceptance_rate"] >= 0.9
        assert spec.last_stats["mean_tokens_per_step"] >= 4.0
