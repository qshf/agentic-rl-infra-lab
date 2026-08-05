#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-agentic-rl-infra-lab:slime}"
MODEL_PATH="${1:-/home/ubuntu/models/Qwen/Qwen3-0.6B}"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "Model path not found: $MODEL_PATH" >&2
  exit 1
fi

docker run --rm --gpus all --ipc=host --shm-size=16g \
  -v "$ROOT:/workspace/agentic-rl-infra-lab" \
  -v "$MODEL_PATH:/models/Qwen3-0.6B:ro" \
  --workdir /workspace/agentic-rl-infra-lab \
  "$IMAGE" \
  bash -lc '
    python scripts/server_preflight.py &&
    python scripts/04_flash_attn_preflight.py &&
    python scripts/01_packing_contract.py &&
    torchrun --standalone --nproc_per_node=4 scripts/03_rank_topology.py --dp 2 --tp 2 &&
    torchrun --standalone --nproc_per_node=2 scripts/02_fsdp_one_step.py --model-path /models/Qwen3-0.6B
  '
