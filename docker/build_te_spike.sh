#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
docker build -f "$ROOT/docker/Dockerfile.te-spike" -t agentic-rl-infra-lab:te-spike "$ROOT"
