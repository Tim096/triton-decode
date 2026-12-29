# triton-decode

LLM decoding engine for Hugging Face causal LMs written in Triton + PyTorch: split-KV GQA attention with `seq_len` early-exit, INT8 and group-wise INT4 KV cache quantization, paged batched decoding, continuous batching with chunked prefill and preemption, and lossless speculative decoding (greedy + unbiased rejection sampling) — all inside whole-step CUDA graphs without modifying model code.

## Single-sequence decode (Qwen3-1.7B, RTX 3070 8 GB)

![Single-sequence decode latency and attention kernel scaling on RTX 3070 8 GB](assets/single_seq_latency.png)

PyTorch 2.14.1, Triton 3.8.0, transformers 5.20.2, torchao 0.18.0, WSL2. Milliseconds per output token (median; same-session `llama.cpp` with `-fa 1`):

| weights | context | llama.cpp (F16 KV) | triton-decode FP16 KV | triton-decode INT8 KV | triton-decode INT4-g32 KV |
|---|---:|---:|---:|---:|---:|
| int4 / Q4_0 | 512 | 4.03 | 3.60 | **3.59** | — |
| int4 / Q4_0 | 2048 | 4.58 | 4.04 | **3.84** | — |
| int4 / Q4_0 | 6144 | 6.02 | 5.28 | 4.55 (2.39 GB) | **4.37** (2.27 GB, 229 tok/s) |
| int4 / Q4_0 | 12288 | 7.87 | 7.40 | 5.52 (3.05 GB) | **5.11** (2.79 GB, 196 tok/s) |
| int4 / Q4_0 | 24576 | — | — | — | **6.69** (3.85 GB, 150 tok/s) |
| fp16 / F16 | 6144 | 12.18 | 11.54 | **10.76** (4.03 GB) | — |
| fp16 / F16 | 12288 | 14.05 | — | **11.74** (4.65 GB) | — |

**Why group-wise `group_size=32` for INT4 KV?** Profiling Qwen3-1.7B revealed Layer 0 Key channel outliers up to `absmax = 394` (`range = 459`). Naive per-token 4-bit quantization across all 128 dims collapses output into gibberish (`1/24` prefix match); splitting `head_dim` into groups of 32 isolates outliers to a single group while keeping each packed half-group at 16 elements (native Tensor-Core K-tile) with a single coalesced 64-byte load (`80 B/token/head`, 3.20x compression vs FP16).

## Second real model family: TinyLlama-1.1B (`LlamaForCausalLM`, GQA 8x, `head_dim=64`)

RTX 3070 8 GB, FP16 weights, verified end-to-end without model modifications:

| mode | context | latency | throughput | peak VRAM | diff tokens vs FP16 / 64 |
|---|---:|---:|---:|---:|---:|
| `Decoder` FP16 KV | 1536 | 6.03 ms | 165.8 tok/s | 2.23 GB | 0 |
| `Decoder` INT8 KV | 1536 | 6.12 ms | 163.5 tok/s | 2.22 GB | **0** (mean logit diff 0.020) |
| `Decoder` INT4-g32 KV | 1536 | 6.24 ms | 160.2 tok/s | 2.22 GB | 4 |
| `BatchedDecoder` Paged INT8 (`B=8`) | 1024 | 7.06 ms/step | **1,133.8 tok/s** | 2.30 GB | — |

## Batched paged decode & continuous batching (Qwen3-1.7B int4)

![Batched paged decode, speculative decoding, and continuous batching on RTX 3070 8 GB](assets/throughput_and_speculative.png)

Static batch (`BatchedDecoder`, ctx ~1024, `block_size=16`, variable-length prompts):

| batch size | paged FP16 KV | FP16 peak VRAM | paged INT8 KV | INT8 peak VRAM |
|---:|---:|---:|---:|---:|
| 1 | 4.02 ms / 249 tok/s | 1.84 GB | 4.13 ms / 242 tok/s | 1.79 GB |
| 4 | 5.11 ms / 782 tok/s | 2.19 GB | **4.98 ms / 804 tok/s** | 1.96 GB |
| 8 | 7.51 ms / 1,066 tok/s | 2.66 GB | **6.66 ms / 1,201 tok/s** | 2.20 GB |
| 16 | 12.36 ms / 1,295 tok/s | 3.63 GB | **10.59 ms / 1,511 tok/s** | **2.68 GB (-944 MB)** |

Continuous batching (`ContinuousBatchEngine`, 24 mixed-length requests with prompts 128–639 tokens and outputs 32–95 tokens, `max_batch_size=8`, `prefill_chunk_size=256`, Paged INT8 KV):
- Sequential `Decoder`: 9.33 s (159.1 tok/s)
- **`ContinuousBatchEngine`**: **6.35 s (233.7 tok/s, 1.47x end-to-end including chunked prefill)**, peak VRAM **2.13 GB**, 0 leaked blocks; verified 4/4 exact token match vs single-sequence `Decoder` under FP16 weights and lossless recompute under forced preemption (`num_blocks=7`).

## Speculative decoding (`Q_len=K` verify kernel + CUDA graph)

Packing `G * K` queries sharing a KV head into one Tensor-Core tile (`2 * 5 = 10 <= 16` for Qwen3-1.7B at `K=5`) verifies 5 tokens with the exact same KV DRAM read as `K=1`:
- Single-layer INT8 verify attention (`ctx=6144`): `K=1` 55.9 us → **`K=5` 57.4 us (+2.7% for 5x tokens)** → `K=8` 65.7 us.
- End-to-end Qwen3-1.7B (int4 + INT8 KV, zero-VRAM `NgramDrafter`, `K=6`, 160 tokens):
  - **Code edit / RAG** (prompt 651): 169.4 → **378.9 tok/s (2.24x speedup**, 3.53 tok/step, 51.6% acceptance, **160/160 exact match**)
  - **Open-ended QA** (prompt 35): 224.0 → **246.0 tok/s (1.10x)**
- Supports both exact greedy (`temperature=0`) and mathematically unbiased **rejection sampling** (`temperature > 0`, `top_p`, `top_k`) with `NgramDrafter` or `ModelDrafter` (verified via Monte Carlo TVD tests).

## Kernel roofline (`H=16, KV=8, D=128`, RTX 3070 413 GB/s peak)

| context | causal FP16 (us) | INT8 Tensor-Core (us) | INT4-g32 coalesced (us / GB/s) | paged INT8 (`block_size=16`, us) |
|---:|---:|---:|---:|---:|
| 512 | 15.3 | 15.7 | 17.0 (39 GB/s) | **13.9** |
| 2048 | 39.8 | 23.1 | **20.6** (128 GB/s) | 24.9 |
| 6144 | 76.4 (329 GB/s, 80% peak) | 49.5 | **43.6** (180 GB/s) | 60.9 |
| 8192 | 103.2 (325 GB/s, 79% peak) | 64.7 | **48.9** (215 GB/s) | 78.3 |
| 16384 | 227.1 | 121.1 | **79.7** (263 GB/s, **2.85x vs FP16**) | — |

## Usage

```python
from triton_decode import Decoder, BatchedDecoder, ContinuousBatchEngine, SpeculativeDecoder

# Single-sequence with FP16, INT8, or group-wise INT4 KV cache
dec = Decoder(model, max_len=24576, kv_cache="int4")

# Speculative decoding (greedy or unbiased rejection sampling)
sdec = SpeculativeDecoder(model, max_len=8192, num_speculative_tokens=4, kv_cache="int8")
tokens = list(sdec.generate(input_ids, max_new_tokens=200, temperature=0.8, top_p=0.95))

# Continuous batching with chunked prefill and preemption
engine = ContinuousBatchEngine(model, max_batch_size=8, max_seq_len=2048, kv_cache="int8", prefill_chunk_size=256)
r0 = engine.add_request(prompt_a, max_new_tokens=128)
r1 = engine.add_request(prompt_b, max_new_tokens=64)
finished = engine.run_all()
```

Supported architectures (no sliding-window layers): Qwen3, Llama, Mistral (non-sliding), and Qwen2, in `fp16` or `bf16`.

## Testing & benchmarks

```bash
pip install -e ".[test]"
pytest
python benchmarks/batched_and_roofline.py
python benchmarks/speculative.py
python benchmarks/full_eval.py
```

`pytest` runs **911 tests** covering FP16/BF16 arbitrary-mask and causal early-exit attention, INT8 and INT4-g32 KV quantization, `BlockManager`, randomized paged attention, `BatchedDecoder`, `ContinuousBatchEngine` (dynamic arrivals, chunked prefill, preemption), `SpeculativeDecoder` (greedy + unbiased rejection sampling TVD check), and four model families.

## License

Apache-2.0
