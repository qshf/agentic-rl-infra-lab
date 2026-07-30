"""V7 GPU experiment: FSDP2 + real HF causal LM + one response-only update.

Launch with two ranks.  This is a learner-only experiment: it validates FSDP
and loss execution independently from rollout, GRPO normalization, or SGLang.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lr", type=float, default=1e-5)
    return parser.parse_args()


def _validate_local_model_path(model_path: str) -> None:
    """Fail early when an explicitly local model path is missing or incomplete."""

    path = Path(model_path).expanduser()
    is_explicit_local_path = path.is_absolute() or model_path.startswith(("./", "../", "~"))
    if not is_explicit_local_path:
        return
    if not path.is_dir():
        raise FileNotFoundError(
            f"--model-path is an explicit local path but does not exist: {path}. "
            "Pass the directory containing config.json, or pass a Hugging Face repo id such as "
            "Qwen/Qwen3-0.6B."
        )
    if not (path / "config.json").is_file():
        raise FileNotFoundError(
            f"--model-path must contain config.json: {path}. "
            "Point to the model snapshot directory rather than its parent cache directory."
        )


def _wrap_fsdp(model, mesh):
    """按从内到外的顺序包装 FSDP2：先 decoder block，最后根模型。"""

    import torch
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    # Transformers 为模型声明不可再拆分的模块类名；通常每个 decoder block 是一个 FSDP 单元。
    layer_names = set(model._no_split_modules or [])
    if not layer_names:
        raise ValueError("model has no _no_split_modules; add an explicit wrap policy before running")
    # 若输入、输出 embedding 共享同一份权重，不能将 embedding 作为独立 FSDP 单元重复包装。
    tied_embeddings = model.config.tie_word_embeddings
    # named_modules() 遍历整个模型树。保留 decoder block；未共享的 embedding 也单独分片，
    # 以避免它长期作为根模型的一部分占用完整参数。
    modules = [
        module
        for _name, module in model.named_modules()
        if module.__class__.__name__ in layer_names
        or (isinstance(module, torch.nn.Embedding) and not tied_embeddings)
    ]
    # 参数计算用 bf16 以节省显存；通信归约用 fp32 以提高梯度求和的数值稳定性。
    policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for module in modules:
        # 以 Qwen 为例：这里依次包装 model.layers.0、model.layers.1 ... 等 decoder block。
        # 两卡时，每张卡平时只保存某个 block 的一半参数；运行到 model.layers.3 时，才临时
        # all-gather 出第 3 层完整权重用于计算，完成后再释放完整副本。
        fully_shard(module, mesh=mesh, mp_policy=policy)
    # 最后包装根 model：它连接已经包装的各层，并分片未单独包装的参数，例如共享 embedding、
    # 最后的 RMSNorm（model.norm）、输出头（lm_head）以及自定义 adapter 或额外 head。
    # buffer（如 rotary embedding 缓存）不属于参数分片，后面会单独通过 dist.broadcast() 同步。
    # 因而一次 forward 会按模型顺序处理 layer 0、layer 1 ...，而不会同时聚齐所有层权重。
    fully_shard(model, mesh=mesh, mp_policy=policy)
    return model


def _find_sharded_parameter(model, dtensor_type):
    """返回一个 FSDP2 分片参数；没有找到时让实验立即失败。"""

    # FSDP2 将已分片的模型参数表示为 DTensor。next() 取第一个匹配项；若没有，
    # 说明 FSDP 包装没有按预期生效，next() 会抛出 StopIteration。
    return next(parameter for parameter in model.parameters() if isinstance(parameter, dtensor_type))


def _assert_fsdp_step_contract(sharded_parameter, before, after, loss, grad_norm) -> tuple[int, int]:
    """验证单步实验的最小 FSDP 训练契约，并返回本地与完整参数大小。"""

    local_numel = sharded_parameter.to_local().numel()
    full_numel = sharded_parameter.numel()
    assert local_numel < full_numel, "parameter was not sharded"
    assert loss.isfinite(), "loss is not finite"
    assert grad_norm > 0, "gradient is zero"
    assert (after - before).norm() > 0, "optimizer did not update the model"
    return local_numel, full_numel


def _initialize_distributed():
    """初始化当前 torchrun rank 的 CUDA、NCCL 通信组和 FSDP device mesh。"""

    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    # torchrun 为每个进程注入 LOCAL_RANK；它决定该进程使用哪张可见 GPU。
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # 初始化 NCCL 通信组，并构建仅含数据并行维度的 device mesh。
    dist.init_process_group("nccl", device_id=local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
    print(f"[rank {rank}] NCCL ready on cuda:{local_rank}", flush=True)
    return torch, dist, local_rank, rank, world_size, mesh


def _load_and_wrap_model(model_path: str, mesh, local_rank: int, rank: int):
    """方案 B：仅 rank 0 在 CPU 加载完整权重，其余 rank 用 meta device 只建骨架，再由 rank 0
    把权重切成分片广播给各 rank。完整权重在整个集群的 CPU 内存里只存在一份。

    详见 docs/fsdp-model-loading-slime-vs-lab.md（方案 B）。"""

    import torch
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

    # tie_word_embeddings=True 的模型与 meta tensor 初始化会 hang（accelerate/verl/slime 已知问题）。
    # 这类模型无法用 meta 骨架，只能退回“所有 rank 都在 CPU 全量加载”（方案 A），此时不再省内存。
    use_meta = not config.tie_word_embeddings
    build_skeleton_on_meta = use_meta and rank != 0

    if build_skeleton_on_meta:
        # 非 rank 0：from_config 在 meta device 上只建网络骨架，不读盘、不分配真实权重（零内存）。
        # dtype 必须与 rank 0 一致（bf16），否则后续 to_empty/broadcast 的分片 dtype 会不匹配。
        from accelerate import init_empty_weights

        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
        model = model.to(torch.bfloat16)  # meta 张量改 dtype 仍留在 meta，只更新元数据
        print(f"[rank {rank}] built meta skeleton (no weights loaded)", flush=True)
    else:
        # rank 0（以及退回方案 A 时的所有 rank）：真正从磁盘读入完整权重到 CPU。
        model = AutoModelForCausalLM.from_pretrained(
            model_path, trust_remote_code=True, dtype=torch.bfloat16
        )
        print(f"[rank {rank}] loaded full weights on CPU", flush=True)
    model.train()

    # 只有 rank 0 的 full_state 是真实权重；meta 骨架的 full_state 是占位，广播时不会被使用。
    full_state = model.state_dict()
    model = _wrap_fsdp(model, mesh)
    print(f"[rank {rank}] FSDP wrapping complete", flush=True)
    # 关键：to_empty 在包括 rank 0 在内的所有 rank 上执行，只为“本 rank 的分片”分配未初始化
    # 的 GPU 存储。因此任何一张 GPU 都不会持有完整模型——不存在“rank 0 把完整权重搬上 GPU”
    # 这一步。完整权重此刻仍只在 CPU（full_state）里。
    model = model.to_empty(device=local_rank)

    # 所有 rank 都参与此调用，但只有 rank 0 的 full_state 是权重来源：
    # - full_state_dict=True：输入是未分片的完整 state dict；FSDP 会按当前布局将参数切成各 rank 的分片。
    # - broadcast_from_rank0=True：rank 0 将这些参数分发给其他 rank；非 0 rank 的 full_state 不参与加载。
    # 参数最终只写入各 rank 本地 GPU 上已由 to_empty 分配好的分片，不会在 GPU 上还原完整模型。
    set_model_state_dict(
        model,
        full_state,
        options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
    )

    # buffer 不是优化器更新的参数（如 BatchNorm 统计量、mask 或缓存）。逐个从 rank 0 广播，
    # 使所有 rank 的 buffer 保持一致；它们不按 FSDP 参数布局分片。
    for _name, buffer in model.named_buffers():
        dist.broadcast(buffer, src=0)
    print(f"[rank {rank}] rank-0 state broadcast complete", flush=True)
    return tokenizer, model


def _build_response_only_batch(tokenizer, rank: int, local_rank: int):
    """为当前 rank 构造一条只在回答 token 上计算 loss 的训练样本。"""

    import torch

    # 每个 rank 使用一条不同的短问答样本；loss_mask 只训练回答 token，不训练 prompt。
    prompts = ["Question: What is 12 * 12?\nAnswer:", "Question: What is 13 + 29?\nAnswer:"]
    responses = [" The answer is 144.", " The answer is 42."]
    prompt_ids = tokenizer.encode(prompts[rank % len(prompts)])
    response_ids = tokenizer.encode(responses[rank % len(responses)], add_special_tokens=False)
    tokens = prompt_ids + response_ids
    loss_mask = [0] * len(prompt_ids) + [1] * len(response_ids)
    input_ids = torch.tensor(tokens, device=local_rank).unsqueeze(0)
    # Causal LM 的 logits 预测下一个 token，因此掩码也去掉第一个位置以保持对齐。
    target_mask = torch.tensor(loss_mask[1:], dtype=torch.float32, device=local_rank)
    return input_ids, target_mask


def _compute_response_only_loss(model, input_ids, target_mask, world_size: int):
    """执行 forward，并只聚合回答 token 的负对数似然。"""

    import torch

    logits = model(input_ids).logits.squeeze(0)[:-1].float()
    targets = input_ids.squeeze(0)[1:]
    # 对每个目标 token 计算负对数概率，再只聚合回答区域的 token。
    token_nll = -torch.log_softmax(logits, dim=-1).gather(-1, targets[:, None]).squeeze(-1)
    local_loss = (token_nll * target_mask).sum() / target_mask.sum().clamp_min(1)
    # FSDP 会在数据并行 rank 间平均梯度；此处缩放本地 loss，使其等价于全局两样本 batch 的均值。
    return local_loss * world_size / world_size


def _run_response_only_update(model, optimizer, tokenizer, rank: int, local_rank: int, world_size: int):
    """执行一次 response-only 更新，并验证 FSDP 参数确实被更新。"""

    import torch
    from torch.distributed.tensor import DTensor

    input_ids, target_mask = _build_response_only_batch(tokenizer, rank, local_rank)

    # 选取一个已分片参数，在更新前后比较它的完整值。
    sharded_parameter = _find_sharded_parameter(model, DTensor)
    before = sharded_parameter.full_tensor().detach().clone()
    optimizer.zero_grad(set_to_none=True)
    print(f"[rank {rank}] starting response-only forward/backward", flush=True)
    loss = _compute_response_only_loss(model, input_ids, target_mask, world_size)
    loss.backward()
    # 在优化器更新前裁剪全局梯度范数，防止单步实验中的异常大梯度。
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    after = sharded_parameter.full_tensor().detach().clone()

    local_numel, full_numel = _assert_fsdp_step_contract(
        sharded_parameter, before, after, loss, grad_norm
    )
    return loss, grad_norm, local_numel, full_numel


def main() -> None:
    args = parse_args()
    # 在启动 NCCL 进程前校验本地模型路径，避免路径错误导致其他 rank 被连带终止。
    _validate_local_model_path(args.model_path)

    # 延迟导入 GPU 依赖，使模型路径校验失败时能直接给出清晰错误。
    torch, dist, local_rank, rank, world_size, mesh = _initialize_distributed()
    tokenizer, model = _load_and_wrap_model(args.model_path, mesh, local_rank, rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    loss, grad_norm, local_numel, full_numel = _run_response_only_update(
        model, optimizer, tokenizer, rank, local_rank, world_size
    )

    if rank == 0:
        print(
            "PASSED: FSDP2 real-model update "
            f"world={world_size} loss={loss.item():.6f} grad_norm={float(grad_norm):.6f} "
            f"shard={local_numel}/{full_numel}"
        )
    # 所有 rank 完成断言后再退出，避免某个进程提前销毁通信组。
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
