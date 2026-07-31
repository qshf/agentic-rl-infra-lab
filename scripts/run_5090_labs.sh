#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH="${1:-/home/ubuntu/models/Qwen/Qwen3-0.6B}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$ROOT/.venv/bin/python"

if [[ ! -x "$PYTHON" ]]; then
  echo "Missing $PYTHON. Run scripts/server_setup.sh first." >&2
  exit 1
fi
if [[ ! -d "$MODEL_PATH" ]]; then
  echo "Model path not found: $MODEL_PATH" >&2
  exit 1
fi

export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" scripts/server_preflight.py
"$PYTHON" scripts/01_packing_contract.py

torchrun --standalone --nproc_per_node=4 scripts/03_rank_topology.py --dp 2 --tp 2
torchrun --standalone --nproc_per_node=2 scripts/02_fsdp_one_step.py --model-path "$MODEL_PATH"
"$PYTHON" scripts/05_throughput_baseline.py \
  --model-path "$MODEL_PATH" \
  --batch-size 1 \
  --seq-len 512 \
  --output runs/v9_baselines.jsonl
