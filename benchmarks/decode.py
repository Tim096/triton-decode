"""Time per output token for several ways of running the same decode step.

Every variant is fed the same tokens (the greedy output of the first one), so
the logits can be compared step by step. The time includes picking the next token
and copying it to the CPU. One JSON line per variant goes to stdout.
"""

import argparse
import gc
import json
import statistics
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer, StaticCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask

from triton_decode import Decoder


def pack_gqa_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """What transformers main does for one query token (huggingface/transformers#49743)."""
    if query.shape[2] != 1:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout, scaling, **kwargs)
    B, H, _, D = query.shape
    KV = key.shape[1]
    out = F.scaled_dot_product_attention(query.reshape(B, KV, H // KV, D), key, value,
                                         attn_mask=attention_mask, scale=scaling)
    return out.reshape(B, H, 1, D).transpose(1, 2).contiguous(), None


AttentionInterface.register("pack_gqa", pack_gqa_forward)
AttentionMaskInterface.register("pack_gqa", sdpa_mask)

# name -> (attention, record the whole step as one CUDA graph)
VARIANTS = {
    "sdpa": ("sdpa", False),
    "pack_gqa": ("pack_gqa", False),
    "pack_gqa+graph": ("pack_gqa", True),
    "triton+graph": ("triton_decode", True),
}


class Compiled:
    """The usual setup: StaticCache and torch.compile(mode="reduce-overhead")."""

    def __init__(self, model, max_len, attention):
        model.set_attn_implementation(attention)
        self.model, self.max_len = model, max_len
        self.compiled = torch.compile(self.forward, mode="reduce-overhead")

    def forward(self, tokens, positions, cache):
        return self.model(input_ids=tokens, position_ids=positions[None], past_key_values=cache,
                          use_cache=True, logits_to_keep=1).logits[:, -1]

    def prefill(self, ids):
        self.cache = StaticCache(config=self.model.config, max_cache_len=self.max_len)
        self.position = torch.tensor([ids.shape[1]], device="cuda")
        return self.forward(ids, torch.arange(ids.shape[1], device="cuda"), self.cache)

    def step(self, token):
        torch.compiler.cudagraph_mark_step_begin()
        logits = self.compiled(token, self.position, self.cache)
        self.position += 1
        return logits


@torch.no_grad()
def rollout(engine, ids, steps, tokens=None):
    logits = engine.prefill(ids).clone()
    fed, seen, times = [], [], []
    for i in range(steps):
        token = logits.argmax(-1, keepdim=True) if tokens is None else tokens[i]
        fed.append(token)
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = engine.step(token)
        logits.argmax(-1).item()
        times.append(time.perf_counter() - start)
        logits = logits.clone()
        seen.append(logits.float())
    return fed, torch.cat(seen), times


parser = argparse.ArgumentParser()
parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
parser.add_argument("--text", required=True, help="text file used as the prompt")
parser.add_argument("--context", type=int, default=6144)
parser.add_argument("--steps", type=int, default=64)
parser.add_argument("--repeat", type=int, default=3)
parser.add_argument("--int4", action="store_true")
parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
args = parser.parse_args()

model = AutoModelForCausalLM.from_pretrained(
    args.model, dtype=torch.bfloat16 if args.int4 else torch.float16).cuda().eval()
if args.int4:
    from torchao.quantization import Int4WeightOnlyConfig, quantize_
    quantize_(model, Int4WeightOnlyConfig(group_size=32, int4_packing_format="tile_packed_to_4d",
                                          set_inductor_config=False))
with open(args.text) as f:
    ids = AutoTokenizer.from_pretrained(args.model)(f.read(), return_tensors="pt").input_ids
if ids.shape[1] < args.context:
    sys.exit(f"{args.text} has only {ids.shape[1]} tokens")
ids = ids[:, :args.context].cuda()

tokens = reference = None
for name in args.variants:
    attention, graph = VARIANTS[name]
    max_len = args.context + args.steps + 8
    engine = (Decoder if graph else Compiled)(model, max_len, attention)
    rollout(engine, ids, args.steps, tokens)  # warm up
    times = []
    for _ in range(args.repeat):
        fed, logits, t = rollout(engine, ids, args.steps, tokens)
        times += t
    if reference is None:
        tokens, reference = fed, logits
    top = reference.topk(2).values
    differs = logits.argmax(-1) != reference.argmax(-1)
    print(json.dumps({
        "engine": name, "weights": "int4" if args.int4 else "fp16", "context": args.context,
        "ms": round(statistics.median(times) * 1e3, 3),
        "mean_abs_logit_diff": round((logits - reference).abs().mean().item(), 5),
        "different_tokens": int(differs.sum()), "steps": args.steps,
        "largest_margin_where_different": round((top[:, 0] - top[:, 1])[differs].max().item(), 4) if differs.any() else 0,
    }), flush=True)
    del engine
    torch.compiler.reset()
    gc.collect()
    torch.cuda.empty_cache()
