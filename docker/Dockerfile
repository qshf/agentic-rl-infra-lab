# Source-aligned base image: slime publishes this image with its patched
# Megatron/SGLang/FlashAttention dependency set.  The lab is copied in without
# changing those core versions; run-time mounts can still replace the source.
ARG BASE_IMAGE=slimerl/slime:latest
FROM ${BASE_IMAGE}

WORKDIR /workspace/agentic-rl-infra-lab
COPY pyproject.toml README.md ./
COPY src ./src
COPY scripts ./scripts
COPY docs ./docs
COPY tests ./tests

# The base image owns CUDA/PyTorch/FlashAttention.  Only install this local
# package, avoiding an accidental dependency upgrade that breaks compiled ops.
RUN python -m pip install --no-deps -e .
