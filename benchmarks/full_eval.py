"""Full evaluation on RTX 3070:
1. Updated kernel roofline (FP16 vs INT8 vs INT4 KV + optimized paged_int8)
2. Qwen3-1.7B INT4 KV end-to-end up to 24K context on 8 GB VRAM
3. ContinuousBatchEngine serving benchmark (24 mixed requests, chunked prefill)
4. Second real model family: TinyLlama-1.1B (LlamaForCausalLM, GQA 8x, head_dim=64)
"""

import gc
import json
import statistics
import time

import torch
import triton
from transformers import AutoModelForCausalLM, AutoTokenizer

from triton_decode import (
    BatchedDecoder,
    ContinuousBatchEngine,
    Decoder,
    decode_attention_causal,
    decode_attention_int4,
    decode_attention_int8,
    paged_decode_attention,
)
from triton_decode.int4_cache import quantize_and_store_kv_int4
from triton_decode.int8_cache import quantize_and_store_kv_int8
from triton_decode.paged_cache import _paged_store_fp_op, _paged_store_int8_op


def bench_kernel_roofline():
    H, KV, D, max_len, block_size = 16, 8, 128, 16384, 16
    scale = D ** -0.5
    dtype = torch.float16
    q = torch.randn(1, H, 1, D, device="cuda", dtype=dtype)
    k = torch.randn(1, KV, max_len, D, device="cuda", dtype=dtype)
    v = torch.randn(1, KV, max_len, D, device="cuda", dtype=dtype)

    # INT8
    k_i8 = torch.empty_like(k, dtype=torch.int8)
    v_i8 = torch.empty_like(v, dtype=torch.int8)
    k_s8 = torch.empty(1, KV, max_len, device="cuda", dtype=torch.float16)
    v_s8 = torch.empty(1, KV, max_len, device="cuda", dtype=torch.float16)
    quantize_and_store_kv_int8(k, v, k_i8, v_i8, k_s8, v_s8, torch.tensor(0, device="cuda", dtype=torch.int64))

    # INT4
    ng = D // 32
    k_p4 = torch.empty(1, KV, max_len, ng, 16, device="cuda", dtype=torch.uint8)
    v_p4 = torch.empty(1, KV, max_len, ng, 16, device="cuda", dtype=torch.uint8)
    k_s4 = torch.empty(1, KV, max_len, ng, device="cuda", dtype=torch.float16)
    k_z4 = torch.empty(1, KV, max_len, ng, device="cuda", dtype=torch.float16)
    v_s4 = torch.empty(1, KV, max_len, ng, device="cuda", dtype=torch.float16)
    v_z4 = torch.empty(1, KV, max_len, ng, device="cuda", dtype=torch.float16)
    quantize_and_store_kv_int4(
        k, v, k_p4, v_p4, k_s4, k_z4, v_s4, v_z4, torch.tensor(0, device="cuda", dtype=torch.int64)
    )

    # Paged (max_len=8192 for direct comparison with earlier roofline)
    n_blks = 8192 // block_size
    perm = torch.randperm(n_blks, device="cuda", dtype=torch.int32)
    bt = perm[None, :]
    slots = (perm[:, None] * block_size + torch.arange(block_size, device="cuda", dtype=torch.int32)[None, :]).reshape(-1)
    kp_fp = torch.empty(n_blks, KV, block_size, D, device="cuda", dtype=dtype)
    vp_fp = torch.empty(n_blks, KV, block_size, D, device="cuda", dtype=dtype)
    _paged_store_fp_op(k[:, :, :8192], v[:, :, :8192], kp_fp, vp_fp, slots)
    kp_i8 = torch.empty(n_blks, KV, block_size, D, device="cuda", dtype=torch.int8)
    vp_i8 = torch.empty(n_blks, KV, block_size, D, device="cuda", dtype=torch.int8)
    ksp = torch.empty(n_blks, KV, block_size, device="cuda", dtype=torch.float16)
    vsp = torch.empty(n_blks, KV, block_size, device="cuda", dtype=torch.float16)
    _paged_store_int8_op(k[:, :, :8192], v[:, :, :8192], kp_i8, vp_i8, ksp, vsp, slots)

    print("=== 1. KERNEL ROOFLINE (FP16 vs INT8 vs INT4 KV & Optimized Paged INT8, H=16 KV=8 D=128) ===")
    for ctx in [512, 2048, 6144, 8192, 16384]:
        sl = torch.tensor([ctx], device="cuda", dtype=torch.int32)
        t_fp = triton.testing.do_bench(lambda: decode_attention_causal(q, k, v, sl, scale), rep=80)
        t_i8 = triton.testing.do_bench(lambda: decode_attention_int8(q, k_i8, v_i8, k_s8, v_s8, sl, scale), rep=80)
        t_i4 = triton.testing.do_bench(lambda: decode_attention_int4(q, k_p4, v_p4, k_s4, k_z4, v_s4, v_z4, sl, scale), rep=80)
        row = {
            "ctx": ctx,
            "fp16_us": round(t_fp * 1e3, 1),
            "int8_us": round(t_i8 * 1e3, 1),
            "int4_us": round(t_i4 * 1e3, 1),
            "int4_28L_ms": round(t_i4 * 28, 2),
            "int4_GBs": round((2 * KV * ctx * (D // 2 + 4 * (D // 32))) / (t_i4 * 1e-3) / 1e9, 1),
        }
        if ctx <= 8192:
            t_pfp = triton.testing.do_bench(lambda: paged_decode_attention(q, kp_fp, vp_fp, bt, sl, scale), rep=80)
            t_pi8 = triton.testing.do_bench(lambda: paged_decode_attention(q, kp_i8, vp_i8, bt, sl, scale, ksp, vsp), rep=80)
            row["paged_fp16_us"] = round(t_pfp * 1e3, 1)
            row["paged_int8_opt_us"] = round(t_pi8 * 1e3, 1)
        print(json.dumps(row), flush=True)


@torch.no_grad()
def bench_qwen3_int4_and_serving():
    print("\n=== 2. QWEN3-1.7B (int4 weights): INT4 KV UP TO 24K & CONTINUOUS BATCHING ===")
    model_id = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).cuda().eval()
    from torchao.quantization import Int4WeightOnlyConfig, quantize_
    quantize_(
        model,
        Int4WeightOnlyConfig(
            group_size=32, int4_packing_format="tile_packed_to_4d", set_inductor_config=False
        ),
    )

    raw = open("/home/dministrator/Side_Project/MLIR/Goal.md", encoding="utf-8", errors="ignore").read()
    base_ids = tok(raw, return_tensors="pt").input_ids
    while base_ids.shape[1] < 25000:
        base_ids = torch.cat([base_ids, base_ids], dim=1)

    # 2a. INT4 KV vs INT8 KV vs FP16 KV up to 24576 context!
    print("--- Qwen3-1.7B Long-Context INT4 KV (6K / 12K / 24K on 8 GB RTX 3070) ---")
    for ctx in [6144, 12288, 24576]:
        ids = base_ids[:, :ctx].cuda()
        steps = 48
        max_len = ctx + steps + 16
        modes = ["int8", "int4"] if ctx <= 12288 else ["int4"]
        ref_toks = None
        for kv_mode in modes:
            torch.cuda.reset_peak_memory_stats()
            dec = Decoder(model, max_len=max_len, kv_cache=kv_mode)
            # warmup
            logits = dec.prefill(ids).clone()
            tok_cur = logits.argmax(-1, keepdim=True)
            for _ in range(8):
                logits = dec.step(tok_cur)
                tok_cur = logits.argmax(-1, keepdim=True)

            # timed rollout
            logits = dec.prefill(ids).clone()
            times, gen_toks = [], []
            for i in range(steps):
                t_in = logits.argmax(-1, keepdim=True) if ref_toks is None else ref_toks[i]
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                logits = dec.step(t_in)
                pred = logits.argmax(-1, keepdim=True)
                pred.item()
                times.append(time.perf_counter() - t0)
                gen_toks.append(pred)
            if ref_toks is None:
                ref_toks = gen_toks
            diff_cnt = sum(1 for a, b in zip(gen_toks, ref_toks) if a.item() != b.item())
            med_ms = statistics.median(times) * 1e3
            peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(json.dumps({
                "model": "Qwen3-1.7B-int4",
                "kv_cache": kv_mode,
                "context": ctx,
                "ms": round(med_ms, 3),
                "tok_s": round(1e3 / med_ms, 1),
                "peak_vram_mb": round(peak_mb, 1),
                "diff_vs_first": diff_cnt,
                "steps": steps,
            }), flush=True)
            del dec
            torch.compiler.reset(); gc.collect(); torch.cuda.empty_cache()

    # 2b. ContinuousBatchEngine serving benchmark (24 mixed requests, chunked prefill=256)
    print("\n--- ContinuousBatchEngine Serving Stress Test (24 mixed requests, max_batch=8, chunk=256, INT8 KV) ---")
    req_specs = [
        (128 + (i * 97) % 512, 32 + (i * 23) % 64) for i in range(24)
    ]
    prompts = [base_ids[:, (i * 53) % 2000 : (i * 53) % 2000 + plen].cuda() for i, (plen, _) in enumerate(req_specs)]

    # Baseline: sequential single-req Decoder (INT8 KV)
    dec_seq = Decoder(model, max_len=1024, kv_cache="int8")
    list(dec_seq.generate(prompts[0], max_new_tokens=8))  # warmup
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    seq_outputs = [list(dec_seq.generate(p, max_new_tokens=mlen)) for p, (_, mlen) in zip(prompts, req_specs)]
    torch.cuda.synchronize()
    seq_dt = time.perf_counter() - t0
    total_out_toks = sum(len(o) for o in seq_outputs)
    del dec_seq
    torch.compiler.reset(); gc.collect(); torch.cuda.empty_cache()

    # ContinuousBatchEngine (max_batch=8, prefill_chunk_size=256, INT8 paged KV)
    torch.cuda.reset_peak_memory_stats()
    eng = ContinuousBatchEngine(
        model, max_batch_size=8, max_seq_len=1024, block_size=16,
        kv_cache="int8", prefill_chunk_size=256, graph_batch_sizes=(1, 2, 4, 8),
    )
    eng.warmup_buckets()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rids = [eng.add_request(p, mlen) for p, (_, mlen) in zip(prompts, req_specs)]
    eng.run_all()
    torch.cuda.synchronize()
    cb_dt = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)

    ttfts = [(eng.finished[r].first_token_time - eng.finished[r].arrival_time) * 1e3 for r in rids]
    cb_toks = sum(len(eng.finished[r].output_ids) for r in rids)
    exact_reqs = sum(1 for r, ref in zip(rids, seq_outputs) if eng.finished[r].output_ids == ref)
    print(json.dumps({
        "requests": len(rids),
        "total_output_tokens": cb_toks,
        "seq_time_s": round(seq_dt, 3),
        "seq_throughput_tok_s": round(total_out_toks / seq_dt, 1),
        "cb_time_s": round(cb_dt, 3),
        "cb_throughput_tok_s": round(cb_toks / cb_dt, 1),
        "serving_speedup": round(seq_dt / cb_dt, 2),
        "mean_ttft_ms": round(statistics.mean(ttfts), 1),
        "decode_steps": eng.decode_steps,
        "preemptions": eng.preemptions,
        "free_blocks_leaked": eng.cache.num_blocks - eng.cache.block_manager.num_free_blocks,
        "exact_match_requests": f"{exact_reqs}/{len(rids)}",
        "peak_vram_mb": round(peak_mb, 1),
    }), flush=True)

    del eng, model
    torch.compiler.reset(); gc.collect(); torch.cuda.empty_cache()


@torch.no_grad()
def bench_tinyllama_second_family():
    print("\n=== 3. SECOND REAL MODEL FAMILY: TinyLlama-1.1B (LlamaForCausalLM, H=32 KV=4 G=8 D=64) ===")
    model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16).cuda().eval()

    raw = open("/home/dministrator/Side_Project/MLIR/Goal.md", encoding="utf-8", errors="ignore").read()
    ids_full = tok(raw, return_tensors="pt").input_ids
    while ids_full.shape[1] < 2048:
        ids_full = torch.cat([ids_full, ids_full], dim=1)

    ctx = 1536  # TinyLlama max_position_embeddings = 2048
    steps = 64
    max_len = 1664
    ids = ids_full[:, :ctx].cuda()

    # 3a. Single-sequence FP16 vs INT8 vs INT4 KV (and compare with SDPA reference logits)
    ref_logits = ref_toks = None
    for kv_mode in ["fp16", "int8", "int4"]:
        torch.cuda.reset_peak_memory_stats()
        dec = Decoder(model, max_len=max_len, kv_cache=kv_mode)
        # warmup
        lg = dec.prefill(ids).clone()
        t_cur = lg.argmax(-1, keepdim=True)
        for _ in range(8):
            lg = dec.step(t_cur)
            t_cur = lg.argmax(-1, keepdim=True)

        lg = dec.prefill(ids).clone()
        times, seen, fed = [], [], []
        for i in range(steps):
            t_in = lg.argmax(-1, keepdim=True) if ref_toks is None else ref_toks[i]
            fed.append(t_in)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            lg = dec.step(t_in)
            lg.argmax(-1).item()
            times.append(time.perf_counter() - t0)
            seen.append(lg.clone().float())
        all_lg = torch.cat(seen)
        if ref_toks is None:
            ref_toks, ref_logits = fed, all_lg
        diff_toks = int((all_lg.argmax(-1) != ref_logits.argmax(-1)).sum())
        mean_diff = (all_lg - ref_logits).abs().mean().item()
        med_ms = statistics.median(times) * 1e3
        peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
        print(json.dumps({
            "model": "TinyLlama-1.1B-fp16",
            "kv_cache": kv_mode,
            "context": ctx,
            "ms": round(med_ms, 3),
            "tok_s": round(1e3 / med_ms, 1),
            "peak_vram_mb": round(peak_mb, 1),
            "mean_abs_logit_diff": round(mean_diff, 5),
            "diff_tokens_vs_fp16": diff_toks,
        }), flush=True)
        del dec
        torch.compiler.reset(); gc.collect(); torch.cuda.empty_cache()

    # 3b. Batched Paged Decode on TinyLlama (batch=8, ctx=1024, INT8 KV)
    torch.cuda.reset_peak_memory_stats()
    bdec = BatchedDecoder(model, max_batch_size=8, max_seq_len=1152, block_size=16, kv_cache="int8", graph_batch_sizes=(8,))
    prompts = [ids_full[:, :1024 - (i % 4) * 19].cuda() for i in range(8)]
    lg = bdec.prefill(prompts)
    nt = lg.argmax(-1)
    for _ in range(4):
        lg = bdec.step(nt)
        nt = lg.argmax(-1)
    lg = bdec.prefill(prompts)
    nt = lg.argmax(-1)
    times = []
    for _ in range(32):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        lg = bdec.step(nt)
        nt = lg.argmax(-1)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    med_ms = statistics.median(times) * 1e3
    print(json.dumps({
        "model": "TinyLlama-1.1B-fp16",
        "mode": "paged-int8-batch8",
        "context": 1024,
        "step_ms": round(med_ms, 3),
        "total_tok_s": round(8 / (med_ms * 1e-3), 1),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }), flush=True)


if __name__ == "__main__":
    bench_kernel_roofline()
    bench_qwen3_int4_and_serving()
    bench_tinyllama_second_family()
