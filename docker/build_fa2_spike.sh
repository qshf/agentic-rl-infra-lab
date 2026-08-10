#!/usr/bin/env bash
set -euo pipefail

readonly image=agentic-rl-infra-lab:fa2-spike
readonly wheel_name=flash_attn-2.8.3+cu13torch2.10cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
wheel_path=${1:?"Usage: $0 /path/to/${wheel_name}"}

if [[ ! -f "${wheel_path}" ]]; then
  echo "FA2 wheel not found: ${wheel_path}" >&2
  exit 1
fi

if [[ "$(basename "${wheel_path}")" != "${wheel_name}" ]]; then
  echo "Expected wheel filename: ${wheel_name}" >&2
  exit 1
fi

build_context=$(mktemp -d "${TMPDIR:-/tmp}/agentic-rl-fa2-build.XXXXXX")
trap 'rm -rf "${build_context}"' EXIT

cp "${wheel_path}" "${build_context}/${wheel_name}"
docker build \
  -f "${project_root}/docker/Dockerfile.fa2-spike" \
  -t "${image}" \
  "${build_context}"
