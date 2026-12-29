"""Tests for BlockManager, Paged KV attention (FP16 & INT8), BatchedDecoder, and multi-model support."""

import pytest
import torch
import torch.nn.functional as F
from transformers import (
    LlamaConfig, LlamaForCausalLM,
    MistralConfig, MistralForCausalLM,
    Qwen2Config, Qwen2ForCausalLM,
    Qwen3Config, Qwen3ForCausalLM,
)

from triton_decode import BatchedDecoder, BlockManager, Decoder, paged_decode_attention
from triton_decode.paged_cache import _paged_store_fp_op, _paged_store_int8_op

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_block_manager_lifecycle():
    bm = BlockManager(num_blocks=6, block_size=4)
    assert bm.num_free_blocks == 6
    s0 = bm.allocate_seq(0, 5)  # uses 2 blocks
    assert len(s0) == 5 and bm.num_free_blocks == 4
    s1 = bm.allocate_seq(1, 4)  # uses 1 block
    assert len(s1) == 4 and bm.num_free_blocks == 3
    # Append 3 tokens to seq 0 (positions 5,6,7 still fit in block 2)
    for _ in range(3):
        bm.append_slot(0)
    assert bm.num_free_blocks == 3
    # Next token allocates a 3rd block for seq 0
    bm.append_slot(0)
    assert bm.num_free_blocks == 2
    bm.free_seq(0)
    assert bm.num_free_blocks == 5
    bm.free_seq(1)
    assert bm.num_free_blocks == 6


@pytest.mark.parametrize("kv_mode", ["fp16", "int8"])
@pytest.mark.parametrize("block_size", [16, 32])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("heads", [(16, 8), (12, 4), (8, 1)])
def test_paged_decode_attention_matches_float64(kv_mode, block_size, dtype, heads):
    torch.manual_seed(42)
    H, KV = heads
    D = 64
    seqlens = [1, 15, 16, 17, 65, 140]
    B = len(seqlens)
    max_seq = max(seqlens)
    max_blocks_per_seq = (max_seq + block_size - 1) // block_size
    num_blocks = B * max_blocks_per_seq + 10

    # Random permutation of physical blocks to test non-contiguous scatter/gather
    perm = torch.randperm(num_blocks).tolist()
    ptr = 0
    block_tables = torch.zeros((B, max_blocks_per_seq), dtype=torch.int32, device="cuda")

    pool_dtype = torch.int8 if kv_mode == "int8" else dtype
    k_pool = torch.zeros((num_blocks, KV, block_size, D), dtype=pool_dtype, device="cuda")
    v_pool = torch.zeros((num_blocks, KV, block_size, D), dtype=pool_dtype, device="cuda")
    k_sp = torch.zeros((num_blocks, KV, block_size), dtype=torch.float16, device="cuda") if kv_mode == "int8" else None
    v_sp = torch.zeros((num_blocks, KV, block_size), dtype=torch.float16, device="cuda") if kv_mode == "int8" else None

    ks_ref, vs_ref = [], []
    for b, L in enumerate(seqlens):
        nb = (L + block_size - 1) // block_size
        blks = perm[ptr:ptr + nb]
        ptr += nb
        block_tables[b, :nb] = torch.tensor(blks, dtype=torch.int32, device="cuda")
        slots = torch.tensor(
            [blks[pos // block_size] * block_size + (pos % block_size) for pos in range(L)],
            dtype=torch.int32, device="cuda",
        )
        k_seq = torch.randn(1, KV, L, D, device="cuda", dtype=dtype)
        v_seq = torch.randn(1, KV, L, D, device="cuda", dtype=dtype)
        ks_ref.append(k_seq)
        vs_ref.append(v_seq)
        if kv_mode == "int8":
            _paged_store_int8_op(k_seq, v_seq, k_pool, v_pool, k_sp, v_sp, slots)
        else:
            _paged_store_fp_op(k_seq, v_seq, k_pool, v_pool, slots)

    q = torch.randn(B, H, 1, D, device="cuda", dtype=dtype)
    ctx_lens = torch.tensor(seqlens, dtype=torch.int32, device="cuda")
    got = paged_decode_attention(q, k_pool, v_pool, block_tables, ctx_lens, D ** -0.5, k_sp, v_sp)

    for b, L in enumerate(seqlens):
        want = F.scaled_dot_product_attention(
            q[b:b+1].double(),
            ks_ref[b].double().repeat_interleave(H // KV, 1),
            vs_ref[b].double().repeat_interleave(H // KV, 1),
        )
        tol = 0.05 if kv_mode == "int8" else (2e-2 if dtype == torch.bfloat16 else 4e-3)
        assert (got[b:b+1].double() - want).abs().max().item() <= tol


@pytest.mark.parametrize("kv_cache", ["fp16", "int8"])
def test_batched_decoder_variable_lengths(kv_cache):
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=512, hidden_size=256, intermediate_size=512,
        num_hidden_layers=3, num_attention_heads=8, num_key_value_heads=4, head_dim=64,
    )
    model = Qwen3ForCausalLM(cfg).to("cuda", torch.float16).eval()
    dec = BatchedDecoder(model, max_batch_size=4, max_seq_len=256, block_size=16, kv_cache=kv_cache)

    # Test B=3 (padded into bucket=4) with wildly different lengths, including length=1
    lengths = [1, 19, 67]
    steps = 12
    full_seqs = [torch.randint(0, 512, (1, L + steps), device="cuda") for L in lengths]
    prompts = [s[:, :L] for s, L in zip(full_seqs, lengths)]

    model.set_attn_implementation("triton_decode")
    step_logits = [dec.prefill(prompts).clone()]
    for t in range(steps):
        next_toks = torch.tensor([full_seqs[b][0, lengths[b] + t].item() for b in range(len(lengths))], device="cuda")
        step_logits.append(dec.step(next_toks).clone())

    # Compare every sequence and every step against independent full forward in SDPA
    model.set_attn_implementation("sdpa")
    tol = 0.06 if kv_cache == "int8" else 0.025
    with torch.no_grad():
        for b, L in enumerate(lengths):
            want = model(input_ids=full_seqs[b], use_cache=False).logits[0][L - 1:]
            got = torch.stack([sl[b] for sl in step_logits])
            assert (got.float() - want.float()).abs().max().item() < tol


@pytest.mark.parametrize("arch", ["qwen3", "llama", "mistral", "qwen2"])
def test_multi_model_architectures(arch):
    torch.manual_seed(0)
    if arch == "qwen3":
        cfg = Qwen3Config(vocab_size=256, hidden_size=128, intermediate_size=256,
                          num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4, head_dim=64)
        model = Qwen3ForCausalLM(cfg)
    elif arch == "llama":
        cfg = LlamaConfig(vocab_size=256, hidden_size=256, intermediate_size=512,
                          num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2)
        model = LlamaForCausalLM(cfg)
    elif arch == "mistral":
        cfg = MistralConfig(vocab_size=256, hidden_size=256, intermediate_size=512,
                            num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=2,
                            sliding_window=None)
        model = MistralForCausalLM(cfg)
    else:
        cfg = Qwen2Config(vocab_size=256, hidden_size=256, intermediate_size=512,
                          num_hidden_layers=2, num_attention_heads=8, num_key_value_heads=4)
        model = Qwen2ForCausalLM(cfg)

    model = model.to("cuda", torch.float16).eval()
    ids = torch.randint(0, 256, (1, 45), device="cuda")
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        want = model(input_ids=ids, use_cache=False).logits[0][29:]

    # 1. Single-sequence FP16 & INT8 Decoder
    for kv_mode, tol in (("fp16", 0.025), ("int8", 0.06)):
        dec = Decoder(model, max_len=128, kv_cache=kv_mode)
        logits = [dec.prefill(ids[:, :30]).clone()]
        logits += [dec.step(ids[:, i:i+1]).clone() for i in range(30, 45)]
        assert (torch.cat(logits).float() - want.float()).abs().max().item() < tol

    # 2. Paged BatchedDecoder (B=2, different lengths)
    bdec = BatchedDecoder(model, max_batch_size=2, max_seq_len=128, block_size=16, kv_cache="int8")
    ids2 = torch.randint(0, 256, (1, 35), device="cuda")
    model.set_attn_implementation("sdpa")
    with torch.no_grad():
        want2 = model(input_ids=ids2, use_cache=False).logits[0][19:]
    model.set_attn_implementation("triton_decode")
    blogits = [bdec.prefill([ids[:, :30], ids2[:, :20]]).clone()]
    for t in range(15):
        toks = torch.tensor([ids[0, 30 + t].item(), ids2[0, 20 + t].item()], device="cuda")
        blogits.append(bdec.step(toks).clone())
    got1 = torch.stack([x[0] for x in blogits])
    got2 = torch.stack([x[1] for x in blogits])
    assert (got1.float() - want.float()).abs().max().item() < 0.06
    assert (got2.float() - want2.float()).abs().max().item() < 0.06
