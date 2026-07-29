#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-agentic-rl-infra-lab:slime}"
BASE_IMAGE="${BASE_IMAGE:-slimerl/slime:latest}"

docker build \
  --build-arg "BASE_IMAGE=$BASE_IMAGE" \
  --tag "$IMAGE" \
  "$ROOT"
