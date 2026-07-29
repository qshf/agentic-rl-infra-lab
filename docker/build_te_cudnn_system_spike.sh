#!/usr/bin/env bash
set -euo pipefail

project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
docker build \
  -f "${project_root}/docker/Dockerfile.te-cudnn-system-spike" \
  -t agentic-rl-infra-lab:te-cudnn-system-spike \
  "${project_root}"
