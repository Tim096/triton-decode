"""Run llama-bench at the same context lengths and print the same JSON lines."""

import argparse
import json
import statistics
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument("--bench", required=True, help="path to llama-bench")
parser.add_argument("--gguf", required=True)
parser.add_argument("--weights", required=True, help="label, e.g. Q4_0")
parser.add_argument("--context", type=int, required=True)
parser.add_argument("--steps", type=int, default=64)
args = parser.parse_args()
out = subprocess.run([args.bench, "-m", args.gguf, "-ngl", "99", "-fa", "1", "-p", "0", "-n", str(args.steps),
                      "-d", str(args.context), "-r", "5", "-o", "jsonl"],
                     check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True).stdout
row = json.loads(out)
print(json.dumps({"engine": "llama.cpp", "weights": args.weights, "context": args.context,
                  "ms": round(1e3 / statistics.median(row["samples_ts"]), 3), "commit": row["build_commit"]}))
