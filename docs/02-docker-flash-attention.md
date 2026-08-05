# Docker and FlashAttention Decision

## Decision

Use a container for GPU infrastructure experiments.  It freezes the CUDA compiler, PyTorch ABI, NCCL, Transformers and attention kernels together, which is much safer than installing a compiled extension into the SGLang or reproduction environment.

The first image is based on `slimerl/slime:latest`, not a random FlashAttention image.  This is the official image recommended by the source framework and therefore is the closest environment to the eventual Megatron/slime experiments.

```bash
cd /home/ubuntu/agentic-rl-infra-lab
docker pull slimerl/slime:latest
bash docker/build.sh
bash docker/run_gpu_labs.sh /home/ubuntu/models/Qwen/Qwen3-0.6B
```

The container receives every GPU, host IPC and 16 GiB shared memory because NCCL/FSDP experiments need multi-process shared-memory communication.  It mounts the model read-only and mounts the project as the working tree, so experiments cannot modify the source model.

## The required proof

Container startup is not success.  `scripts/04_flash_attn_preflight.py` imports the **FlashAttention-2 varlen API** and executes forward plus backward on two packed sequences.  Only the line below licenses the next V7 step:

```text
PASSED: FA2 varlen forward/backward
```

The test is deliberately lower-level than Transformers.  It proves that the exact kernel accepts `cu_seqlens` on the current GPU.  A plain import does not prove that a kernel image exists for the GPU.

## Blackwell caveat

The RTX 5090 is Blackwell (`sm_120`).  The official FlashAttention repository currently lists FlashAttention-2 CUDA support through Ampere/Ada/Hopper, while FlashAttention-4 targets Hopper and Blackwell and recommends its CUDA 13 extra.  FlashAttention-4 is not a drop-in replacement for the FA2 varlen API that slime's current FSDP packing path expects.

Therefore the experiment has two valid outcomes:

1. FA2 varlen preflight passes: use this source-aligned container for padding-vs-packing parity and throughput experiments.
2. FA2 varlen preflight fails: do not implement fake packing.  Keep FSDP experiments in this container, then decide separately whether to adapt a FA4/CuTe path or retain a block-diagonal attention fallback.  That is a framework integration task, not an environment-install task.

Do not switch the existing SGLang rollout container to this image.  The learner kernel sandbox and the rollout service are intentionally separate while training infrastructure is being learned.
