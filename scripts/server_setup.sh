#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is required to create the isolated GPU environment." >&2
  exit 1
fi

uv venv .venv
uv pip install --python .venv/bin/python -e '.[gpu]'
echo "Environment ready: $ROOT/.venv"
echo "Next: bash scripts/run_5090_labs.sh /home/ubuntu/models/Qwen/Qwen3-0.6B"
