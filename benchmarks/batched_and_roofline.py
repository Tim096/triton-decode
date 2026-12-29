"""End-to-end Qwen3-1.7B benchmarks: INT8 KV vs FP16 KV vs llama.cpp, Batched Paged throughput, and Kernel Roofline."""

import argparse
import gc
import json
import os
import statistics
import subprocess
import time

import torch
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

from triton_decode import (
    BatchedDecoder,
    Decoder,
    decode_attention,
    decode_attention_causal,
    decode_attention_int8,
    paged_decode_attention,
)
from triton_decode.int8_cache import quantize_and_store_kv_int8
from triton_decode.paged_cache import _paged_store_fp_op, _paged_store_int8_op


def run_roofline():
    H, KV, D, max_len, block_size = 16, 8, 128, 8192, 16
    scale = D ** -0.5
    dtype = torch.float16
    q = torch.randn(1, H, 1, D, device="cuda", dtype=dtype)
    k = torch.randn(1, KV, max_len, D, device="cuda", dtype=dtype)
    v = torch.randn(1, KV, max_len, D, device="cuda", dtype=dtype)

    k_i8 = torch.empty_like(k, dtype=torch.int8)
    v_i8 = torch.empty_like(v, dtype=torch.int8)
    k_sc = torch.empty(1, KV, max_len, device="cuda", dtype=torch.float16)
    v_sc = torch.empty(1, KV, max_len, device="cuda", dtype=torch.float16)
    quantize_and_store_kv_int8(k, v, k_i8, v_i8, k_sc, v_sc, torch.tensor(0, device="cuda", dtype=torch.int64))

    # Paged pools (randomized physical blocks)
    n_blks = max_len // block_size
    perm = torch.randperm(n_blks, device="cuda", dtype=torch.int32)
    bt = perm[None, :]
    slots = (perm[:, None] * block_size + torch.arange(block_size, device="cuda", dtype=torch.int32)[None, :]).reshape(-1)
    kp_fp = torch.empty(n_blks, KV, block_size, D, device="cuda", dtype=dtype)
    vp_fp = torch.empty(n_blks, KV, block_size, D, device="cuda", dtype=dtype)
    _paged_store_fp_op(k, v, kp_fp, vp_fp, slots)

    kp_i8 = torch.empty(n_blks, KV, block_size, D, device="cuda", dtype=torch.int8)
    vp_i8 = torch.empty(n_blks, KV, block_size, D, device="cuda", dtype=torch.int8)
    ksp = torch.empty(n_blks, KV, block_size, device="cuda", dtype=torch.float16)
    vsp = torch.empty(n_blks, KV, block_size, device="cuda", dtype=torch.float16)
    _paged_store_int8_op(k, v, kp_i8, vp_i8, ksp, vsp, slots)

    print("=== KERNEL ROOFLINE (Qwen3-1.7B dims H=16 KV=8 D=128, max_len=8192, fp16, RTX 3070 peak=413 GB/s) ===")
    rows = []
    for ctx in [512, 2048, 6144, 8192]:
        mask = torch.zeros(1, 1, 1, max_len, device="cuda", dtype=torch.bool)
        mask[:, :, :, :ctx] = True
        sl = torch.tensor([ctx], device="cuda", dtype=torch.int32)

        t_mask = triton.testing.do_bench(lambda: decode_attention(q, k, v, mask, scale), rep=80)
        t_fp = triton.testing.do_bench(lambda: decode_attention_causal(q, k, v, sl, scale), rep=80)
        t_i8 = triton.testing.do_bench(lambda: decode_attention_int8(q, k_i8, v_i8, k_sc, v_sc, sl, scale), rep=80)
        t_pfp = triton.testing.do_bench(lambda: paged_decode_attention(q, kp_fp, vp_fp, bt, sl, scale), rep=80)
        t_pi8 = triton.testing.do_bench(lambda: paged_decode_attention(q, kp_i8, vp_i8, bt, sl, scale, ksp, vsp), rep=80)

        bytes_fp = 2 * KV * ctx * D * 2
        bytes_i8 = 2 * KV * ctx * (D + 2)
        row = {
            "ctx": ctx,
            "mask_fp16_us": round(t_mask * 1e3, 1),
            "causal_fp16_us": round(t_fp * 1e3, 1),
            "causal_fp16_28L_ms": round(t_fp * 28, 2),
            "causal_fp16_GBs": round(bytes_fp / (t_fp * 1e-3) / 1e9, 1),
            "int8_us": round(t_i8 * 1e3, 1),
            "int8_28L_ms": round(t_i8 * 28, 2),
            "int8_GBs": round(bytes_i8 / (t_i8 * 1e-3) / 1e9, 1),
            "paged_fp16_us": round(t_pfp * 1e3, 1),
            "paged_int8_us": round(t_pi8 * 1e3, 1),
        }
        rows.append(row)
        print(json.dumps(row))
    return rows


@torch.no_grad()
def rollout_single(engine, ids, steps, tokens=None):
    logits = engine.prefill(ids).clone()
    fed, seen, times = [], [], []
    for i in range(steps):
        tok = logits.argmax(-1, keepdim=True) if tokens is None else tokens[i]
        fed.append(tok)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        logits = engine.step(tok)
        logits.argmax(-1).item()
        times.append(time.perf_counter() - t0)
        seen.append(logits.clone().float())
    return fed, torch.cat(seen), times


def run_e2e_single(model_id, text_path, llama_bench, q4_gguf, f16_gguf, contexts, steps=64, repeat=3):
    print("\n=== END-TO-END SINGLE-SEQ (Qwen3-1.7B, FP16-KV vs INT8-KV vs llama.cpp) ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    raw = open(text_path, encoding="utf-8", errors="ignore").read()
    base_ids = tok(raw, return_tensors="pt").input_ids
    while base_ids.shape[1] < max(contexts) + 16:
        base_ids = torch.cat([base_ids, base_ids], dim=1)

    results = []
    for use_int4 in [True, False]:
        w_label = "int4" if use_int4 else "fp16"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16 if use_int4 else torch.float16
        ).cuda().eval()
        if use_int4:
            from torchao.quantization import Int4WeightOnlyConfig, quantize_
            quantize_(
                model,
                Int4WeightOnlyConfig(
                    group_size=32, int4_packing_format="tile_packed_to_4d", set_inductor_config=False
                ),
            )

        for ctx in contexts:
            if not use_int4 and ctx > 8192:
                # fp16 weights (~3.4GB) + fp16 KV @ 12K would risk OOM on 8GB; test int8 KV even there!
                kv_modes = ["int8"]
            else:
                kv_modes = ["fp16", "int8"]

            ids = base_ids[:, :ctx].cuda()
            max_len = ctx + steps + 8
            ref_tokens = ref_logits = None

            for kv_mode in kv_modes:
                torch.cuda.reset_peak_memory_stats()
                dec = Decoder(model, max_len=max_len, kv_cache=kv_mode)
                rollout_single(dec, ids, steps, ref_tokens)  # warmup
                times = []
                for _ in range(repeat):
                    fed, logits, t = rollout_single(dec, ids, steps, ref_tokens)
                    times += t
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                if ref_tokens is None:
                    ref_tokens, ref_logits = fed, logits
                differs = logits.argmax(-1) != ref_logits.argmax(-1)
                mean_diff = (logits - ref_logits).abs().mean().item()
                row = {
                    "engine": f"triton-{kv_mode}+graph",
                    "weights": w_label,
                    "context": ctx,
                    "ms": round(statistics.median(times) * 1e3, 3),
                    "tok_s": round(1.0 / statistics.median(times), 1),
                    "peak_vram_mb": round(peak_mb, 1),
                    "mean_abs_logit_diff": round(mean_diff, 5),
                    "different_tokens": int(differs.sum()),
                    "steps": steps,
                }
                results.append(row)
                print(json.dumps(row), flush=True)
                del dec
                torch.compiler.reset()
                gc.collect()
                torch.cuda.empty_cache()

            # Compare with llama.cpp at the same context
            gguf = q4_gguf if use_int4 else f16_gguf
            if llama_bench and gguf:
                try:
                    env = os.environ.copy()
                    lib_dirs = [os.path.dirname(llama_bench), os.path.expanduser("~/cuda/lib64")]
                    env["LD_LIBRARY_PATH"] = ":".join(lib_dirs) + ":" + env.get("LD_LIBRARY_PATH", "")
                    out = subprocess.run(
                        [llama_bench, "-m", gguf, "-ngl", "99", "-fa", "1", "-p", "0",
                         "-n", str(steps), "-d", str(ctx), "-r", "3", "-o", "jsonl"],
                        check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
                    ).stdout
                    lrow = json.loads(out)
                    ms = 1e3 / statistics.median(lrow["samples_ts"])
                    row = {
                        "engine": "llama.cpp",
                        "weights": "Q4_0" if use_int4 else "F16",
                        "context": ctx,
                        "ms": round(ms, 3),
                        "tok_s": round(1e3 / ms, 1),
                    }
                    results.append(row)
                    print(json.dumps(row), flush=True)
                except Exception as e:
                    print(f"llama.cpp skipped ctx={ctx}: {e}")

        del model
        torch.compiler.reset()
        gc.collect()
        torch.cuda.empty_cache()
    return results


@torch.no_grad()
def run_batched_paged(model_id, text_path, context=1024, batch_sizes=(1, 2, 4, 8, 16), steps=32):
    print(f"\n=== BATCHED PAGED DECODE THROUGHPUT (Qwen3-1.7B int4, ctx={context}, block_size=16) ===")
    tok = AutoTokenizer.from_pretrained(model_id)
    raw = open(text_path, encoding="utf-8", errors="ignore").read()
    base_ids = tok(raw, return_tensors="pt").input_ids
    while base_ids.shape[1] < context + 16:
        base_ids = torch.cat([base_ids, base_ids], dim=1)

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).cuda().eval()
    from torchao.quantization import Int4WeightOnlyConfig, quantize_
    quantize_(
        model,
        Int4WeightOnlyConfig(
            group_size=32, int4_packing_format="tile_packed_to_4d", set_inductor_config=False
        ),
    )

    max_seq_len = context + steps + 16
    results = []
    for kv_mode in ["fp16", "int8"]:
        for B in batch_sizes:
            try:
                torch.cuda.reset_peak_memory_stats()
                dec = BatchedDecoder(
                    model, max_batch_size=B, max_seq_len=max_seq_len,
                    block_size=16, kv_cache=kv_mode, graph_batch_sizes=(B,),
                )
                # Slightly staggered lengths (realistic variable-length batch)
                prompts = [base_ids[:, :max(16, context - (i % 4) * 17)].cuda() for i in range(B)]
                # Warmup
                logits = dec.prefill(prompts)
                next_toks = logits.argmax(-1)
                for _ in range(4):
                    logits = dec.step(next_toks)
                    next_toks = logits.argmax(-1)

                # Timed run
                logits = dec.prefill(prompts)
                next_toks = logits.argmax(-1)
                times = []
                for _ in range(steps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    logits = dec.step(next_toks)
                    next_toks = logits.argmax(-1)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)

                med_ms = statistics.median(times) * 1e3
                peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
                row = {
                    "mode": f"paged-{kv_mode}",
                    "batch_size": B,
                    "context": context,
                    "step_ms": round(med_ms, 3),
                    "total_tok_s": round(B / (med_ms * 1e-3), 1),
                    "per_seq_tok_s": round(1.0 / (med_ms * 1e-3), 1),
                    "peak_vram_mb": round(peak_mb, 1),
                }
                results.append(row)
                print(json.dumps(row), flush=True)
                del dec
            except RuntimeError as e:
                print(json.dumps({"mode": f"paged-{kv_mode}", "batch_size": B, "context": context, "error": str(e)[:120]}), flush=True)
            torch.compiler.reset()
            gc.collect()
            torch.cuda.empty_cache()

    del model
    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--text", default="/home/dministrator/Side_Project/MLIR/Goal.md")
    parser.add_argument("--llama-bench", default="/home/dministrator/llm-ref/llama.cpp/build/bin/llama-bench")
    parser.add_argument("--q4-gguf", default="/home/dministrator/models/qwen3-1.7b-q4_0.gguf")
    parser.add_argument("--f16-gguf", default="/home/dministrator/models/qwen3-1.7b-f16.gguf")
    args = parser.parse_args()

    run_roofline()
    run_e2e_single(args.model, args.text, args.llama_bench, args.q4_gguf, args.f16_gguf, contexts=[512, 2048, 6144, 12288])
    run_batched_paged(args.model, args.text, context=1024, batch_sizes=(1, 2, 4, 8, 16), steps=32)
