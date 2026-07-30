#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
container_name=agentic-rl-te-cudnn-lab
image=agentic-rl-infra-lab:te-cudnn-system-spike
model_path="${1:-/home/ubuntu/models/Qwen/Qwen3-0.6B}"
gpu_ids="${GPU_IDS:-0,1,2,3}"
container_model_path=/models/Qwen3-0.6B

if [[ ! -f "${model_path}/config.json" ]]; then
  echo "Model directory must contain config.json: ${model_path}" >&2
  exit 1
fi

if docker container inspect "${container_name}" >/dev/null 2>&1; then
  if [[ "$(docker inspect -f '{{.State.Running}}' "${container_name}")" != "true" ]]; then
    docker start "${container_name}"
  fi
else
  docker run -d \
    --name "${container_name}" \
    --gpus "\"device=${gpu_ids}\"" \
    -v "${project_root}:/workspace/agentic-rl-infra-lab" \
    -v "${model_path}:${container_model_path}:ro" \
    -w /workspace/agentic-rl-infra-lab \
    --entrypoint bash \
    "${image}" \
    -lc 'exec sleep infinity'
fi

docker ps --filter "name=^/${container_name}$" \
  --format 'container={{.Names}} image={{.Image}} status={{.Status}}'
echo "model=${container_model_path} host_model=${model_path} gpus=${gpu_ids}"
