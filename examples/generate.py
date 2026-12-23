import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from triton_decode import Decoder

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
parser.add_argument("--prompt", default="Explain what a KV cache is in two sentences.")
parser.add_argument("--max-len", type=int, default=2048)
parser.add_argument("--max-new-tokens", type=int, default=200)
parser.add_argument("--int4", action="store_true")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
if args.int4:
    from torchao.quantization import Int4WeightOnlyConfig, quantize_
    quantize_(model, Int4WeightOnlyConfig(group_size=32, int4_packing_format="tile_packed_to_4d",
                                          set_inductor_config=False))

decoder = Decoder(model, args.max_len)
text = tokenizer.apply_chat_template([{"role": "user", "content": args.prompt}],
                                     tokenize=False, add_generation_prompt=True, enable_thinking=False)
ids = tokenizer(text, return_tensors="pt").input_ids.cuda()

tokens, start = [], None
for token in decoder.generate(ids, args.max_new_tokens, tokenizer.eos_token_id):
    start = start or time.perf_counter()
    tokens.append(token)
elapsed = time.perf_counter() - start
print(tokenizer.decode(tokens, skip_special_tokens=True))
print(f"\n{len(tokens) - 1} tokens after the first, {(len(tokens) - 1) / elapsed:.1f} tok/s")
