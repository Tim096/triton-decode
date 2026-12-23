# triton-decode

Greedy decoding for Hugging Face models with a single-token attention kernel written in Triton.

Qwen3-1.7B, batch size 1, RTX 3070, milliseconds per output token:

| weights | context | transformers 5.20 | transformers main | triton-decode | llama.cpp |
|---|---|---|---|---|---|
| int4 | 512 | 6.96 | 6.50 | 3.80 | 3.80 |
| int4 | 2048 | 10.95 | 9.28 | 4.48 | 4.31 |
| int4 | 6144 | 22.73 | 16.90 | 5.76 | 5.63 |
| fp16 | 512 | 12.00 | 11.72 | 9.53 | 9.60 |
| fp16 | 2048 | 15.87 | 14.29 | 10.20 | 10.14 |
| fp16 | 6144 | 27.54 | 21.75 | 11.41 | 11.41 |

Both transformers columns use `StaticCache` and `torch.compile(mode="reduce-overhead")`. "main" is the attention change from [#49743](https://github.com/huggingface/transformers/pull/49743), which is merged but not in 5.20. The int4 formats are not the same: torchao stores a scale and a zero point for every 32 weights, llama.cpp's Q4_0 only a scale, so it reads about 10% fewer bytes. I compared speed, not output quality.

## Where the time went

With 6144 tokens in the cache, attention took 18.3 of the 21.7 ms the GPU was busy per token. The cache is about 700 MB, which this card can read in 1.8 ms.

PyTorch hands a single query token to a kernel meant for long queries, and transformers 5.20 first copies the keys and values once per query head in the group. The kernel in [attention.py](triton_decode/attention.py) splits the cache along its length instead. Each chunk of 64 keys computes a partial softmax for all query heads that share the KV head, and a second kernel merges the chunks. All 28 layers together take 2.0 ms.

That left about 3.7 ms per token in which the GPU was idle, waiting for the CPU to get through the `torch.compile` wrappers. [decoder.py](triton_decode/decoder.py) records the compiled forward pass into one CUDA graph and replays it for each token. The grid covers the whole static cache and unused chunks exit after reading their mask, so the graph is recorded once and works for any prompt that fits.

I left the int4 matmul alone. torchao's kernel needs 3.0 ms and reading the weights alone takes 2.7.

## Usage

```bash
pip install -e ".[int4]"
python examples/generate.py --int4 --prompt "Explain what a KV cache is."
```

```python
from triton_decode import Decoder

decoder = Decoder(model, max_len=8192)
for token in decoder.generate(input_ids, max_new_tokens=200, eos_token_id=tokenizer.eos_token_id):
    ...
```

`decoder.prefill(ids)` and `decoder.step(token)` return logits if you want to sample yourself. To use only the attention kernel, call `triton_decode.register()` and load the model with `attn_implementation="triton_decode"`.

It handles one sequence at a time, in fp16 or bf16, for models that go through the transformers attention interface and have no sliding window layers. I have only run it on Qwen3. Prefill still goes through PyTorch's SDPA.

## Checking the output

```bash
pip install -e ".[test]"
pytest
```

The tests compare the kernel with float64 attention over different lengths, head counts and masks, and the decoder with a full forward pass on a small random model. They need a GPU but no download.

In the benchmark every variant is fed the same 64 tokens. The logits differ from plain SDPA by as much as the transformers main version does (0.028 against 0.030 on average for int4 at 6144). In that run the most likely token differed at two of the 64 steps. At one the top two were tied, at the other they were 0.125 apart, which is one bf16 step at that size.

## Running the benchmark

```bash
benchmarks/run.sh path/to/Qwen3-1.7B prompt.txt
benchmarks/run.sh path/to/Qwen3-1.7B prompt.txt path/to/llama-bench f16.gguf q4_0.gguf
```

The prompt file needs at least 6144 tokens. I used [LangRef.md](https://github.com/llvm/llvm-project/blob/main/mlir/docs/LangRef.md) from MLIR. The time per token includes choosing the next token and copying it to the CPU, and the numbers are medians. The table above is from [nvidia-geforce-rtx-3070.jsonl](benchmarks/results/nvidia-geforce-rtx-3070.jsonl): PyTorch 2.12, Triton 3.7, torchao 0.18, llama.cpp 0b144e8 with flash attention on, under WSL2.

## License

Apache-2.0
