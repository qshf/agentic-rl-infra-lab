#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
container_name=agentic-rl-te-cudnn-lab
image=agentic-rl-infra-lab:te-cudnn-system-spike

if docker container inspect "${container_name}" >/dev/null 2>&1; then
  if [[ "$(docker inspect -f '{{.State.Running}}' "${container_name}")" != "true" ]]; then
    docker start "${container_name}"
  fi
else
  docker run -d \
    --name "${container_name}" \
    --gpus all \
    -v "${project_root}:/workspace/agentic-rl-infra-lab" \
    -w /workspace/agentic-rl-infra-lab \
    --entrypoint bash \
    "${image}" \
    -lc 'exec sleep infinity'
fi

docker ps --filter "name=^/${container_name}$" \
  --format 'container={{.Names}} image={{.Image}} status={{.Status}}'
