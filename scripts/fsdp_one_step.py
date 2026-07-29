"""V7 GPU experiment: FSDP2 + real HF causal LM + one response-only update.

Launch with two ranks.  This is a learner-only experiment: it validates FSDP
and loss execution independently from rollout, GRPO normalization, or SGLang.
"""

from __future__ import annotations

import argparse
import os


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    return parser.parse_args()


def _wrap_fsdp(model, mesh):
    """Mirror slime's FSDP2 order: decoder layers first, then the root model."""

    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    layer_names = set(model._no_split_modules or [])
    if not layer_names:
        raise ValueError("model has no _no_split_modules; add an explicit wrap policy before running")
    tied_embeddings = model.config.tie_word_embeddings
    modules = [
        module
        for _name, module in model.named_modules()
        if module.__class__.__name__ in layer_names
        or (isinstance(module, torch.nn.Embedding) and not tied_embeddings)
    ]
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for module in modules:
        fully_shard(module, mesh=mesh, mp_policy=policy)
    fully_shard(model, mesh=mesh, mp_policy=policy)
    return model


def main() -> None:
    args = parse_args()
    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor
    from transformers import AutoModelForCausalLM, AutoTokenizer

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
    print(f"[rank {rank}] NCCL ready on cuda:{local_rank}", flush=True)

    # Tied models are deliberately constructed on CPU on every rank.  This is
    # the same safe branch used by slime's FSDP backend before rank-0 broadcast.
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, dtype=torch.bfloat16
    )
    model.train()
    full_state = model.state_dict()
    model = _wrap_fsdp(model, mesh)
    print(f"[rank {rank}] FSDP wrapping complete", flush=True)
    if rank == 0:
        model = model.to(device=local_rank, non_blocking=True)
    else:
        model = model.to_empty(device=local_rank)
    set_model_state_dict(
        model,
        full_state,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
    )
    for _name, buffer in model.named_buffers():
        dist.broadcast(buffer, src=0)
    print(f"[rank {rank}] rank-0 state broadcast complete", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    prompts = ["Question: What is 12 * 12?\nAnswer:", "Question: What is 13 + 29?\nAnswer:"]
    responses = [" The answer is 144.", " The answer is 42."]
    prompt_ids = tokenizer.encode(prompts[rank % len(prompts)])
    response_ids = tokenizer.encode(responses[rank % len(responses)], add_special_tokens=False)
    tokens = prompt_ids + response_ids
    loss_mask = [0] * len(prompt_ids) + [1] * len(response_ids)
    input_ids = torch.tensor(tokens, device=local_rank).unsqueeze(0)
    target_mask = torch.tensor(loss_mask[1:], dtype=torch.float32, device=local_rank)

    sharded_parameter = next(
        parameter for parameter in model.parameters() if isinstance(parameter, DTensor)
    )
    before = sharded_parameter.full_tensor().detach().clone()
    optimizer.zero_grad(set_to_none=True)
    print(f"[rank {rank}] starting response-only forward/backward", flush=True)
    logits = model(input_ids).logits.squeeze(0)[:-1].float()
    targets = input_ids.squeeze(0)[1:]
    token_nll = -torch.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
    local_loss = (token_nll * target_mask).sum() / target_mask.sum().clamp_min(1)
    # FSDP averages gradients over DP ranks.  Scale local sample loss so this is
    # the mean over the global two-sample batch.
    loss = local_loss * world_size / world_size
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    after = sharded_parameter.full_tensor().detach().clone()

    local_numel = sharded_parameter.to_local().numel()
    full_numel = sharded_parameter.numel()
    assert local_numel < full_numel, "parameter was not sharded"
    assert torch.isfinite(loss), "loss is not finite"
    assert grad_norm > 0, "gradient is zero"
    assert (after - before).norm() > 0, "optimizer did not update the model"
    if rank == 0:
        print(
            "PASSED: FSDP2 real-model update "
            f"world={world_size} loss={loss.item():.6f} grad_norm={float(grad_norm):.6f} "
            f"shard={local_numel}/{full_numel}"
        )
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
