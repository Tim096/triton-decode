#!/bin/bash
# Usage: run.sh MODEL_DIR TEXT_FILE [LLAMA_BENCH F16_GGUF Q4_0_GGUF]
# Writes benchmarks/results/<gpu>.jsonl. Nothing else should be using the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=.
python=${PYTHON:-python3}
model=$1 text=$2 bench=${3:-} f16=${4:-} q4=${5:-}
gpu=$($python -c 'import torch; print(torch.cuda.get_device_name().lower().replace(" ", "-"))')
out=benchmarks/results/$gpu.jsonl
$python - > "$out" <<'PY'
import json, platform, torch, transformers, triton
try:
    import torchao; ao = torchao.__version__
except ImportError:
    ao = None
print(json.dumps({"gpu": torch.cuda.get_device_name(), "platform": platform.platform(), "torch": torch.__version__,
                  "triton": triton.__version__, "transformers": transformers.__version__, "torchao": ao}))
PY
for context in 512 2048 6144; do
  $python benchmarks/decode.py --model "$model" --text "$text" --context $context --int4 >> "$out"
  [ -z "$bench" ] || $python benchmarks/llama_cpp.py --bench "$bench" --gguf "$q4" --weights Q4_0 --context $context >> "$out"
  $python benchmarks/decode.py --model "$model" --text "$text" --context $context >> "$out"
  [ -z "$bench" ] || $python benchmarks/llama_cpp.py --bench "$bench" --gguf "$f16" --weights F16 --context $context >> "$out"
done
$python benchmarks/table.py "$out"
