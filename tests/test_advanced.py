"""Tests for INT4 KV cache, unbiased speculative rejection sampling, and ContinuousBatchEngine."""

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from triton_decode import (
    ContinuousBatchEngine,
    Decoder,
    ModelDrafter,
    NgramDrafter,
    SpeculativeDecoder,
    decode_attention_int4,
)
from triton_decode.int4_cache import quantize_and_store_kv_int4

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


# ---------------------------------------------------------------------------
# 1. INT4 KV Cache tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("heads", [(16, 8), (12, 4), (8, 1)])
@pytest.mark.parametrize("length", [1, 64, 129, 513, 1200])
def test_int4_quantize_and_attention_matches_dequantized_float64(length, heads, head_dim, dtype):
    torch.manual_seed(3)
    H, KV = heads
    max_len = length + 64
    q = torch.randn(1, H, 1, head_dim, device="cuda", dtype=dtype)
    k = torch.randn(1, KV, length, head_dim, device="cuda", dtype=dtype)
    v = torch.randn(1, KV, length, head_dim, device="cuda", dtype=dtype)
    # Include an all-zero token to verify zero-range safety
    k[:, :, 0, :] = 0
    v[:, :, 0, :] = 0

    ng = head_dim // 32
    kp = torch.zeros(1, KV, max_len, ng, 16, device="cuda", dtype=torch.uint8)
    vp = torch.zeros(1, KV, max_len, ng, 16, device="cuda", dtype=torch.uint8)
    ks = torch.zeros(1, KV, max_len, ng, device="cuda", dtype=torch.float16)
    kz = torch.zeros(1, KV, max_len, ng, device="cuda", dtype=torch.float16)
    vs = torch.zeros(1, KV, max_len, ng, device="cuda", dtype=torch.float16)
    vz = torch.zeros(1, KV, max_len, ng, device="cuda", dtype=torch.float16)
    quantize_and_store_kv_int4(
        k, v, kp, vp, ks, kz, vs, vz, torch.tensor(0, device="cuda", dtype=torch.int64)
    )

    sl = torch.tensor([length], device="cuda", dtype=torch.int32)
    got = decode_attention_int4(q, kp, vp, ks, kz, vs, vz, sl, head_dim ** -0.5)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()

    # Reconstruct exact dequantized K, V in float64 to verify zero kernel math error
    def unpack(packed, sc, zp):
        lo = (packed[:, :, :length] & 0x0F).float()
        hi = ((packed[:, :, :length] >> 4) & 0x0F).float()
        full = torch.cat([lo, hi], dim=-1)  # [1, KV, length, ng, 32]
        deq = full * sc[:, :, :length].float()[..., None] + zp[:, :, :length].float()[..., None]
        return deq.reshape(1, KV, length, head_dim).double()

    k_deq = unpack(kp, ks, kz).repeat_interleave(H // KV, 1)
    v_deq = unpack(vp, vs, vz).repeat_interleave(H // KV, 1)
    want_deq = F.scaled_dot_product_attention(q.double(), k_deq, v_deq)
    tol = 2.5e-2 if dtype == torch.bfloat16 else 5e-3
    assert (got.double() - want_deq).abs().max().item() <= tol


def test_int4_decoder_end_to_end():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=256, intermediate_size=512,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=64,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()
    dec = Decoder(model, max_len=256, kv_cache="int4")

    for prompt_len in (5, 90, 1, 64):
        torch.manual_seed(prompt_len)
        ids = torch.randint(0, 256, (1, prompt_len + 20), device="cuda")
        model.set_attn_implementation("triton_decode")
        logits = [dec.prefill(ids[:, :prompt_len]).clone()]
        logits += [dec.step(ids[:, i:i + 1]).clone() for i in range(prompt_len, ids.shape[1])]

        model.set_attn_implementation("sdpa")
        with torch.no_grad():
            want = model(input_ids=ids, use_cache=False).logits[0][prompt_len - 1:]
        got = torch.cat(logits)
        assert not torch.isnan(got).any()
        # 4-bit KV has wider quantization noise than INT8 but still tracks reference logits closely
        assert (got.float() - want.float()).abs().mean().item() < 0.08


# ---------------------------------------------------------------------------
# 2. Speculative Rejection Sampling (unbiased distribution check)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("use_draft_probs", [True, False])
def test_speculative_rejection_sampling_unbiased(use_draft_probs):
    """Verify first-token marginal distribution matches exact target p(x) within Monte Carlo bound."""
    torch.manual_seed(0)
    V = 12
    cfg = Qwen3Config(
        vocab_size=V, hidden_size=64, intermediate_size=128,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()
    spec = SpeculativeDecoder(model, max_len=64, num_speculative_tokens=2, kv_cache="fp16")

    prompt = torch.randint(0, V, (1, 10), device="cuda")
    first_tok = int(spec.prefill(prompt).argmax(-1).item())

    # Exact target distribution p(next | prompt, first_tok)
    spec._set_cache_len(10)
    spec.verify_step(first_tok, [0, 0])
    target_logits = spec._verify_logits[0].float().clone()
    T = 0.8
    p_exact = torch.softmax(target_logits / T, dim=-1).cpu()

    # Deliberately skewed draft distribution q != p
    q_skew = torch.softmax(torch.linspace(-2.0, 2.0, V, device="cuda"), dim=-1)
    counts = torch.zeros(V)
    N = 1500
    gen = torch.Generator(device="cuda").manual_seed(1234)
    for _ in range(N):
        spec._set_cache_len(10)
        d0 = int(torch.multinomial(q_skew, 1, generator=gen).item())
        d1 = int(torch.multinomial(q_skew, 1, generator=gen).item())
        emitted, _ = spec.sample_verify_step(
            first_tok, [d0, d1],
            draft_probs=[q_skew, q_skew] if use_draft_probs else None,
            temperature=T, generator=gen,
        )
        counts[emitted[0]] += 1

    emp = counts / N
    tvd = 0.5 * (emp - p_exact).abs().sum().item()
    # For V=12, N=1500, expected random TVD ~ 0.03; biased sampler would be > 0.25
    assert tvd < 0.07, f"Distribution mismatch: TVD={tvd:.4f}, emp={emp.tolist()}, exact={p_exact.tolist()}"


def test_speculative_sampling_generate_end_to_end():
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=32,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()
    dmodel = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()
    prompt = torch.randint(0, 128, (1, 20), device="cuda")

    for drafter in (NgramDrafter(), ModelDrafter(dmodel, max_len=128)):
        spec = SpeculativeDecoder(model, max_len=128, num_speculative_tokens=3, kv_cache="int8", drafter=drafter)
        gen = torch.Generator(device="cuda").manual_seed(42)
        toks = list(spec.generate(prompt, max_new_tokens=20, temperature=0.9, top_p=0.95, top_k=40, generator=gen))
        assert len(toks) == 20
        assert all(0 <= t < 128 for t in toks)


# ---------------------------------------------------------------------------
# 3. ContinuousBatchEngine: dynamic arrivals, chunked prefill, preemption
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kv_cache", ["fp16", "int8"])
def test_continuous_batch_dynamic_and_chunked_prefill(kv_cache):
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=64,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()

    # Mix of tiny, medium, and multi-chunk prompts (> prefill_chunk_size=16) with staggered arrivals
    prompts = [
        torch.randint(0, 256, (1, L), device="cuda")
        for L in (1, 15, 37, 67, 22, 51, 8, 43)
    ]
    max_news = [12, 6, 15, 10, 18, 8, 5, 14]

    # Ground truth from single-seq Decoder (same kv_cache mode)
    ref_dec = Decoder(model, max_len=160, kv_cache=kv_cache)
    expected = [list(ref_dec.generate(p, max_new_tokens=m)) for p, m in zip(prompts, max_news)]

    engine = ContinuousBatchEngine(
        model, max_batch_size=4, max_seq_len=160, block_size=16,
        kv_cache=kv_cache, prefill_chunk_size=16,
    )
    # Enqueue first 3 requests, then drip-feed remaining requests mid-execution
    req_ids = [engine.add_request(prompts[i], max_news[i]) for i in range(3)]
    next_to_add = 3
    step_i = 0
    while engine.has_unfinished or next_to_add < len(prompts):
        if next_to_add < len(prompts) and step_i % 3 == 0:
            req_ids.append(engine.add_request(prompts[next_to_add], max_news[next_to_add]))
            next_to_add += 1
        engine.step()
        step_i += 1

    # Verify zero block leaks and 100% exact outputs vs independent single-sequence Decoder
    assert engine.cache.block_manager.num_free_blocks == engine.cache.num_blocks
    for i, rid in enumerate(req_ids):
        assert engine.finished[rid].output_ids == expected[i], f"Mismatch on req {i} ({kv_cache})"


def test_chunked_prefill_can_hold_the_last_decode_block():
    torch.manual_seed(1)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=64,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()
    engine = ContinuousBatchEngine(
        model, max_batch_size=2, max_seq_len=128, block_size=16,
        num_blocks=3, kv_cache="fp16", prefill_chunk_size=16,
    )
    prompts = [torch.randint(0, 256, (1, n), device="cuda") for n in (14, 33)]
    expected = []
    for p in prompts:
        rid = engine.add_request(p, 8)
        expected.append(engine.run_all()[rid].output_ids)

    # A reaches 16 cached tokens as B prefills its first block. B's second
    # chunk takes the last free block while A is still the only decoder.
    ids = [engine.add_request(p, 8) for p in prompts]
    for _ in range(32):
        if not engine.has_unfinished:
            break
        engine.step()
    assert not engine.has_unfinished
    assert engine.preemptions > 0
    assert [engine.finished[rid].output_ids for rid in ids] == expected
    assert engine.cache.block_manager.num_free_blocks == 3

    with pytest.raises(ValueError, match="KV pool"):
        engine.add_request([1] * 49, 1)
    assert not engine.has_unfinished


def test_continuous_batch_preemption_under_memory_pressure():
    """Force KV pool exhaustion to verify preemption + recompute preserves exact output and frees all blocks."""
    torch.manual_seed(1)
    cfg = Qwen3Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=64,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()

    prompts = [torch.randint(0, 256, (1, 20), device="cuda") for _ in range(4)]
    max_new = 24  # Each sequence grows from 20 -> 44 tokens = 3 blocks of size 16

    ref_dec = Decoder(model, max_len=128, kv_cache="fp16")
    expected = [list(ref_dec.generate(p, max_new_tokens=max_new)) for p in prompts]

    # 4 seqs * 3 blocks = 12 blocks needed concurrently, but we only give 7 blocks!
    # At startup 3 seqs fit (2 blocks each = 6 blocks); as they cross 32 tokens, preemption MUST trigger.
    engine = ContinuousBatchEngine(
        model, max_batch_size=4, max_seq_len=128, block_size=16,
        num_blocks=7, kv_cache="fp16", prefill_chunk_size=32,
    )
    req_ids = [engine.add_request(p, max_new) for p in prompts]
    engine.run_all()

    assert engine.preemptions >= 1, "Expected at least one preemption under tight num_blocks=7"
    assert engine.cache.block_manager.num_free_blocks == 7
    for i, rid in enumerate(req_ids):
        assert engine.finished[rid].output_ids == expected[i], f"Preempted req {i} output diverged!"
