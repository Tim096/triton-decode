"""Benchmark Q_len=K split-KV verify kernels and lossless speculative decoding on Qwen3-1.7B."""

import argparse
import gc
import json
import statistics
import time

import torch
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

from triton_decode import (
    Decoder,
    NgramDrafter,
    SpeculativeDecoder,
    decode_attention_causal,
    decode_attention_int8,
    verify_attention_causal,
    verify_attention_int8,
)
from triton_decode.int8_cache import quantize_and_store_kv_int8


def bench_verify_kernel():
    H, KV, D, max_len, ctx = 16, 8, 128, 8192, 6144
    scale = D ** -0.5
    dtype = torch.float16
    k = torch.randn(1, KV, max_len, D, device="cuda", dtype=dtype)
    v = torch.randn(1, KV, max_len, D, device="cuda", dtype=dtype)
    k_i8 = torch.empty_like(k, dtype=torch.int8)
    v_i8 = torch.empty_like(v, dtype=torch.int8)
    k_sc = torch.empty(1, KV, max_len, device="cuda", dtype=torch.float16)
    v_sc = torch.empty(1, KV, max_len, device="cuda", dtype=torch.float16)
    quantize_and_store_kv_int8(k, v, k_i8, v_i8, k_sc, v_sc, torch.tensor(0, device="cuda", dtype=torch.int64))

    print("=== VERIFY KERNEL MICROBENCH (H=16, KV=8, D=128, ctx=6144, fp16) ===")
    for K in [1, 2, 4, 5, 8]:
        q = torch.randn(1, H, K, D, device="cuda", dtype=dtype)
        tl = torch.tensor([ctx + K], device="cuda", dtype=torch.int32)
        if K == 1:
            t_fp = triton.testing.do_bench(lambda: decode_attention_causal(q, k, v, tl, scale), rep=80)
            t_i8 = triton.testing.do_bench(lambda: decode_attention_int8(q, k_i8, v_i8, k_sc, v_sc, tl, scale), rep=80)
        else:
            t_fp = triton.testing.do_bench(lambda: verify_attention_causal(q, k, v, tl, scale), rep=80)
            t_i8 = triton.testing.do_bench(lambda: verify_attention_int8(q, k_i8, v_i8, k_sc, v_sc, tl, scale), rep=80)
        print(json.dumps({
            "K": K, "ctx": ctx,
            "fp16_us": round(t_fp * 1e3, 1), "fp16_28L_ms": round(t_fp * 28, 2),
            "int8_us": round(t_i8 * 1e3, 1), "int8_28L_ms": round(t_i8 * 28, 2),
        }), flush=True)


@torch.no_grad()
def bench_e2e_speculative(model_id, doc_path):
    print("\n=== END-TO-END QWEN3-1.7B (int4 weights, INT8 KV): VERIFY COST & REAL SPECULATIVE SPEEDUP ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).cuda().eval()
    from torchao.quantization import Int4WeightOnlyConfig, quantize_
    quantize_(
        model,
        Int4WeightOnlyConfig(
            group_size=32, int4_packing_format="tile_packed_to_4d", set_inductor_config=False
        ),
    )

    doc_text = open(doc_path, encoding="utf-8", errors="ignore").read()
    base_ids = tok(doc_text, return_tensors="pt").input_ids
    while base_ids.shape[1] < 6500:
        base_ids = torch.cat([base_ids, base_ids], dim=1)

    # 1. Measure raw verify step latency for K=1 vs K=5 (num_spec=4) vs K=8 (num_spec=7)
    print("--- Whole-step Verify CUDA Graph Latency (ms/step) ---")
    for ctx in [512, 2048, 6144]:
        ids = base_ids[:, :ctx].cuda()
        max_len = ctx + 128

        # K=1 baseline (Decoder, int8 KV)
        dec1 = Decoder(model, max_len=max_len, kv_cache="int8")
        dec1.prefill(ids)
        for _ in range(5):
            dec1.step(1)
        dec1.prefill(ids)
        t1 = []
        for _ in range(32):
            torch.cuda.synchronize()
            s = time.perf_counter()
            out = dec1.step(1)
            out.argmax(-1).item()
            t1.append(time.perf_counter() - s)
        ms1 = statistics.median(t1) * 1e3
        del dec1
        torch.compiler.reset(); gc.collect(); torch.cuda.empty_cache()

        row = {"ctx": ctx, "K1_ms": round(ms1, 3)}
        for num_spec in [4, 7]:
            K = num_spec + 1
            sdec = SpeculativeDecoder(model, max_len=max_len, num_speculative_tokens=num_spec, kv_cache="int8")
            sdec.prefill(ids)
            dummy_draft = [1] * num_spec
            for _ in range(3):
                sdec._set_cache_len(ctx)
                sdec.verify_step(1, dummy_draft)
            tk = []
            for _ in range(32):
                sdec._set_cache_len(ctx)
                torch.cuda.synchronize()
                s = time.perf_counter()
                sdec.verify_step(1, dummy_draft)
                tk.append(time.perf_counter() - s)
            msk = statistics.median(tk) * 1e3
            row[f"K{K}_ms"] = round(msk, 3)
            row[f"K{K}_ratio"] = round(msk / ms1, 3)
            del sdec
            torch.compiler.reset(); gc.collect(); torch.cuda.empty_cache()
        print(json.dumps(row), flush=True)

    # 2. Real lossless end-to-end workloads with NgramDrafter (Prompt Lookup, 0 extra VRAM)
    print("\n--- Real Lossless End-to-End Generation (NgramDrafter vs Baseline Decoder, int4 + INT8 KV) ---")
    # Workload A: Technical code/doc editing & extraction (high prompt overlap — classic RAG / Copilot workload)
    code_snippet = open("/home/dministrator/Side_Project/triton-decode/triton_decode/decoder.py").read()[:2600]
    prompt_code = (
        "Here is a Python module:\n\n```python\n" + code_snippet + "\n```\n\n"
        "Rewrite the `Decoder` class cleanly with the exact same method names and docstrings, "
        "keeping the implementation faithful to the code above:\n```python\n"
    )
    # Workload B: Open-ended explanation (low prompt overlap — honest worst-case check)
    prompt_open = (
        "Explain in detail how flash decoding and paged KV caching improve LLM inference latency "
        "and memory utilization on consumer GPUs like the RTX 3070.\n\nAnswer:\n"
    )

    for wname, ptext in [("code_edit_rag", prompt_code), ("open_ended", prompt_open)]:
        p_ids = tok(ptext, return_tensors="pt").input_ids.cuda()
        gen_len = 160
        max_len = p_ids.shape[1] + gen_len + 32

        # Baseline Decoder (K=1)
        dec = Decoder(model, max_len=max_len, kv_cache="int8")
        list(dec.generate(p_ids, max_new_tokens=16))  # warmup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref_toks = list(dec.generate(p_ids, max_new_tokens=gen_len, eos_token_id=tok.eos_token_id))
        torch.cuda.synchronize()
        base_dt = time.perf_counter() - t0
        base_tps = len(ref_toks) / base_dt
        del dec
        torch.compiler.reset(); gc.collect(); torch.cuda.empty_cache()

        # SpeculativeDecoder (num_spec=5, K=6, NgramDrafter)
        sdec = SpeculativeDecoder(
            model, max_len=max_len, num_speculative_tokens=5, kv_cache="int8",
            drafter=NgramDrafter(max_ngram=4, min_ngram=2),
        )
        list(sdec.generate(p_ids, max_new_tokens=16))  # warmup
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        got_toks = list(sdec.generate(p_ids, max_new_tokens=gen_len, eos_token_id=tok.eos_token_id))
        torch.cuda.synchronize()
        spec_dt = time.perf_counter() - t0
        spec_tps = len(got_toks) / spec_dt

        exact_match = (got_toks == ref_toks)
        print(json.dumps({
            "workload": wname,
            "prompt_len": int(p_ids.shape[1]),
            "generated": len(got_toks),
            "exact_token_match": exact_match,
            "base_tok_s": round(base_tps, 1),
            "spec_tok_s": round(spec_tps, 1),
            "speedup": round(spec_tps / base_tps, 2),
            "stats": sdec.last_stats,
        }), flush=True)
        del sdec
        torch.compiler.reset(); gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--doc", default="/home/dministrator/Side_Project/MLIR/Goal.md")
    args = parser.parse_args()
    bench_verify_kernel()
    bench_e2e_speculative(args.model, args.doc)
