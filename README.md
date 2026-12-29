# triton-decode

Greedy decoding for Hugging Face causal LMs with custom Triton split-KV GQA attention kernels, symmetric INT8 KV cache quantization, paged batched decoding, and whole-step CUDA graphs.

## Single-sequence decode

Qwen3-1.7B, batch size 1, RTX 3070 8 GB (WSL2, PyTorch 2.14.1, Triton 3.8.0, transformers 5.20.2, torchao 0.18.0), milliseconds per output token (median of 64 steps x 3 repeats; same-session `llama.cpp` with `-fa 1`):

| weights | context | llama.cpp (F16 KV) | triton-decode (FP16 KV) | triton-decode (INT8 KV) | INT8 KV VRAM saved | INT8 diff tokens / 64 |
|---|---:|---:|---:|---:|---:|---:|
| int4 / Q4_0 | 512 | 4.03 | 3.60 | **3.59** | — | 4 |
| int4 / Q4_0 | 2048 | 4.58 | 4.04 | **3.84** | 76 MB | 1 |
| int4 / Q4_0 | 6144 | 6.02 | 5.28 | **4.55** | 297 MB | 1 |
| int4 / Q4_0 | 12288 | 7.87 | 7.40 | **5.52** | 627 MB | 1 |
| fp16 / F16 | 512 | 10.22 | 9.83 | **9.81** | — | 3 |
| fp16 / F16 | 2048 | 10.70 | 10.33 | **10.09** | 75 MB | 2 |
| fp16 / F16 | 6144 | 12.18 | 11.54 | **10.76** | 299 MB | 1 |
| fp16 / F16 | 12288 | 14.05 | — | **11.74** | 4.65 GB peak | — |

The int4 formats are not the same: torchao stores a scale and zero point per 32 weights, while `llama.cpp` Q4_0 stores only a scale.

## Batched paged decode

Qwen3-1.7B (int4 weights), context ~1024 (variable-length prompts, `block_size=16`), RTX 3070 8 GB:

| batch size | paged FP16 KV (ms/step) | paged FP16 KV (tok/s) | FP16 peak VRAM | paged INT8 KV (ms/step) | paged INT8 KV (tok/s) | INT8 peak VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4.02 | 249.0 | 1840 MB | 4.13 | 242.0 | 1786 MB |
| 2 | 4.34 | 460.5 | 1954 MB | 4.45 | 449.7 | 1840 MB |
| 4 | 5.11 | 782.3 | 2189 MB | **4.98** | **803.9** | 1958 MB |
| 8 | 7.51 | 1,065.5 | 2662 MB | **6.66** | **1,200.5** | 2199 MB |
| 16 | 12.36 | 1,294.8 | 3626 MB | **10.59** | **1,511.2** | **2682 MB** |

## Speculative decoding

A single-step verify kernel (`verify_attention_causal` / `verify_attention_int8`) packs all `G * K` queries sharing a KV head into one Tensor-Core tile (`2 * 5 = 10 <= 16` for Qwen3-1.7B at `K=5`), so verifying 5 tokens reads the exact same KV bytes as decoding 1 token:

Single-layer INT8 verify attention (`H=16, KV=8, D=128, ctx=6144`, RTX 3070):
- `K=1`: 55.9 us (28 layers: 1.57 ms)
- `K=5`: **57.4 us** (28 layers: **1.61 ms**, +2.7% for 5x tokens)
- `K=8`: 65.7 us (28 layers: 1.84 ms)

End-to-end Qwen3-1.7B (int4 weights + INT8 KV, zero-VRAM `NgramDrafter`, `num_speculative_tokens=5`, 160 generated tokens):

| workload | prompt len | Decoder (`K=1`) | SpeculativeDecoder (`K=6`) | speedup | mean tok/step | acceptance |
|---|---:|---:|---:|---:|---:|---:|
| Code edit / RAG | 651 | 169.4 tok/s | **378.9 tok/s** | **2.24x** | 3.53 | 51.6% |
| Open-ended QA | 35 | 224.0 tok/s | **246.0 tok/s** | **1.10x** | 1.26 | 5.2% |

Code edit / RAG matched the baseline token-for-token (160/160 exact match). On open-ended QA under `bf16` + `int4`, the `M=6` GEMM and `M=1` GEMV paths can differ by a bf16 ULP on near-tied logits, occasionally diverging on greedy argmax.

## Kernel roofline

Single-layer decode attention (`H=16, KV=8, D=128`, `max_len=8192`, FP16 query) on RTX 3070 (measured streaming bandwidth peak: 413 GB/s):

| context | mask FP16 (us) | causal early-exit FP16 (us / GB/s) | INT8 Tensor-Core (us / GB/s) | paged FP16 (`B=16`, us) | paged INT8 (`B=16`, us) |
|---:|---:|---:|---:|---:|---:|
| 512 | 19.1 | 17.9 (117 GB/s) | **15.6** (68 GB/s) | 19.9 | 37.6 |
| 2048 | 65.3 | 39.8 (211 GB/s) | **23.1** (184 GB/s) | 32.7 | 31.8 |
| 6144 | 82.3 | 76.4 (329 GB/s, 80% peak) | **49.5** (258 GB/s) | 81.4 | 63.0 |
| 8192 | 113.3 | 103.2 (325 GB/s, 79% peak) | **64.7** (263 GB/s) | 109.2 | 78.3 |

## Design

- **Causal `seq_len` early-exit (`attention.py`)**: Reads the active length from a static-address GPU scalar instead of scanning a boolean mask. Inactive splits return immediately with zero global reads or writes, and the merge kernel only loops over active splits.
- **Per-token, per-KV-head symmetric INT8 KV (`int8_cache.py`)**: A single fused Triton kernel quantizes and stores new K/V tokens in-place (`int8` + one `fp16` scale per `(kv_head, token)`, 1.56% metadata overhead at `head_dim=128`, ~49% smaller KV footprint). Inside the attention kernel, scales are folded into the `O(C)` attention scores and normalized softmax weights so the `O(C*D)` matmuls run directly on Tensor Cores (`int8 -> fp16/bf16`) without materializing dequantized K/V tiles.
- **Paged KV cache & CUDA graph buckets (`paged_cache.py`, `decoder.py`)**: A `BlockManager` allocates fixed-size physical blocks (`block_size=16`) per sequence so variable-length prompts share a single KV pool with no left-padding. `BatchedDecoder` captures one whole-step CUDA graph per batch bucket via `torch.library.custom_op` and replays it with static-address `slot_mapping`, `block_tables`, and `context_lens`.

## Usage

```bash
pip install -e ".[int4]"
python examples/generate.py --int4 --prompt "Explain what a KV cache is."
```

Single-sequence decoding (FP16 or INT8 KV cache):

```python
from triton_decode import Decoder

decoder = Decoder(model, max_len=8192, kv_cache="int8")  # or "fp16"
for token in decoder.generate(input_ids, max_new_tokens=200, eos_token_id=tokenizer.eos_token_id):
    ...
```

Batched paged decoding with variable-length prompts:

```python
from triton_decode import BatchedDecoder

decoder = BatchedDecoder(model, max_batch_size=8, max_seq_len=2048, block_size=16, kv_cache="int8")
outputs = decoder.generate([prompt_1, prompt_2, prompt_3], max_new_tokens=128, eos_token_id=tokenizer.eos_token_id)
```

Speculative decoding (zero-VRAM prompt lookup or custom/small draft model):

```python
from triton_decode import SpeculativeDecoder

decoder = SpeculativeDecoder(model, max_len=8192, num_speculative_tokens=4, kv_cache="int8")
for token in decoder.generate(input_ids, max_new_tokens=200, eos_token_id=tokenizer.eos_token_id):
    ...
```

Supported model architectures (verified via `transformers` `AttentionInterface`, no sliding-window layers): Qwen3, Llama, Mistral (non-sliding), and Qwen2, in `fp16` or `bf16`. Prefill uses PyTorch SDPA.

## Testing & benchmarks

```bash
pip install -e ".[test]"
pytest
python benchmarks/batched_and_roofline.py
python benchmarks/speculative.py
```

`pytest` runs 844 tests checking arbitrary-mask FP16/BF16 attention, causal `seq_len` early-exit, INT8 quantization and attention accuracy, `BlockManager`, randomized non-contiguous paged attention (FP16 and INT8), end-to-end `Decoder` and `BatchedDecoder`, and all four model architectures against float64 / full-forward SDPA references.

## License

Apache-2.0
