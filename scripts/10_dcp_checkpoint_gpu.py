"""第 10 课 GPU 实验：torch.distributed.checkpoint 分布式存/取 + 变 world-size 恢复。

用 ``torchrun`` 启动，分两次运行验证一个完整的可恢复 checkpoint：

    # 1) 两卡保存（FSDP2 分片 → DCP 分布式写 + manifest + rank0 标量 extras）
    torchrun --nproc_per_node=2 scripts/10_dcp_checkpoint_gpu.py --mode save --ckpt-dir runs/dcp_ckpt

    # 2) 单卡加载同一 checkpoint（world_size 2 → 1，靠 DCP reshard 能力恢复）
    torchrun --nproc_per_node=1 scripts/10_dcp_checkpoint_gpu.py --mode load --ckpt-dir runs/dcp_ckpt --allow-reshard

模型故意用小的玩具网络，让“变 world-size 恢复”这条最关键的路径能在几秒内跑完。它复用
``checkpointing`` 的 manifest 契约：DCP 负责分片的 model/optimizer；scheduler、RNG、训练游标
这些 rank0 标量用普通 ``torch.save`` 落盘，manifest 记录二者共同构成的可恢复组件。
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.checkpointing import (  # noqa: E402
    CheckpointManifest,
    read_manifest,
    validate_restore_world_size,
    write_manifest,
)


SAVE_SEED = 0
FRESH_SEED = 4321
GLOBAL_STEP = 1
NEXT_ROLLOUT_ID = 7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("save", "load"), required=True)
    parser.add_argument("--ckpt-dir", type=Path, required=True)
    parser.add_argument("--allow-reshard", action="store_true")
    return parser.parse_args()


def _init():
    import torch
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=local_rank)
    mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("dp",))
    return torch, dist, local_rank, dist.get_rank(), dist.get_world_size(), mesh


def _build_and_train(torch, mesh, local_rank: int, seed: int):
    """确定性地构造并训练一步玩具 FSDP2 模型；相同 seed 在任意 world-size 下得到相同完整权重。"""

    import torch.nn as nn
    from torch.distributed.fsdp import fully_shard

    torch.manual_seed(seed)
    with torch.device(f"cuda:{local_rank}"):
        model = nn.Sequential(nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 256))
    for module in model:
        if isinstance(module, nn.Linear):
            fully_shard(module, mesh=mesh)
    fully_shard(model, mesh=mesh)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
    # 固定输入让一步更新完全确定；每个 rank 用同一份数据即可，重点是可复现的权重。
    torch.manual_seed(seed + 1)
    inputs = torch.randn(8, 256, device=local_rank)
    optimizer.zero_grad(set_to_none=True)
    model(inputs).pow(2).mean().backward()
    optimizer.step()
    scheduler.step()
    return model, optimizer, scheduler


def _reference_weight(torch, mesh, local_rank: int):
    """重建保存前那份确定性权重，作为加载正确性的黄金对照（与 world-size 无关）。"""

    model, _optimizer, _scheduler = _build_and_train(torch, mesh, local_rank, SAVE_SEED)
    return model[0].weight.full_tensor().detach().clone()


def _save(torch, dist, local_rank, rank, world_size, mesh, ckpt_dir: Path) -> None:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict

    model, optimizer, scheduler = _build_and_train(torch, mesh, local_rank, SAVE_SEED)
    model_state, optim_state = get_state_dict(model, optimizer)
    dcp.save({"model": model_state, "optim": optim_state}, checkpoint_id=str(ckpt_dir))

    if rank == 0:
        # rank0 标量（scheduler / RNG / 训练游标）不分片，用普通 torch.save 落盘。
        torch.save(
            {
                "scheduler": scheduler.state_dict(),
                "rng": torch.get_rng_state(),
                "global_step": GLOBAL_STEP,
                "next_rollout_id": NEXT_ROLLOUT_ID,
            },
            ckpt_dir / "rank0_extras.pt",
        )
        manifest = CheckpointManifest(
            schema_version=1,
            global_step=GLOBAL_STEP,
            next_rollout_id=NEXT_ROLLOUT_ID,
            world_size=world_size,
            components=("model", "optimizer", "scheduler", "rng"),
        )
        write_manifest(ckpt_dir / "manifest.json", manifest)
        print(f"PASSED: saved DCP checkpoint world={world_size} step={GLOBAL_STEP} -> {ckpt_dir}")
    # 等待所有 rank 完成分片写入与 rank0 元数据落盘，再统一释放 NCCL 通信资源。
    dist.barrier()
    dist.destroy_process_group()


def _load(torch, dist, local_rank, rank, world_size, mesh, ckpt_dir: Path, allow_reshard: bool) -> None:
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

    manifest = read_manifest(ckpt_dir / "manifest.json")
    # 拓扑守卫：world-size 变了必须显式允许（DCP 具备 reshard 能力）。
    validate_restore_world_size(manifest, world_size, allow_reshard=allow_reshard)

    # 用保存时的固定 seed 重建“训练一步后的预期完整权重”，作为不依赖 checkpoint 内容的黄金对照。
    reference = _reference_weight(torch, mesh, local_rank)

    # 全新（不同 seed）模型：加载前必须与黄金对照不同，才能证明 load 真的写入了权重。
    fresh, fresh_opt, fresh_sched = _build_and_train(torch, mesh, local_rank, FRESH_SEED)
    before = fresh[0].weight.full_tensor().detach().clone()
    assert not torch.allclose(before, reference), "fresh model already matched checkpoint"

    # 获取 FSDP/DCP 兼容的分片状态字典；DCP 会按当前 world-size 读入并重分片这些张量。
    model_state, optim_state = get_state_dict(fresh, fresh_opt)
    dcp.load({"model": model_state, "optim": optim_state}, checkpoint_id=str(ckpt_dir))
    # 将已填充的状态字典写回 FSDP 模型和 AdamW，既恢复参数也恢复优化器动量等状态。
    set_state_dict(fresh, fresh_opt, model_state_dict=model_state, optim_state_dict=optim_state)

    # 将 DTensor 聚合成完整权重，与黄金对照比较，验证 load 确实覆盖了 fresh 模型的参数。
    after = fresh[0].weight.full_tensor().detach().clone()
    assert torch.allclose(after, reference, atol=1e-5), "loaded weights do not match saved checkpoint"

    # scheduler、RNG 和训练游标是小型 rank0 元数据，不走 DCP 分片文件，单独恢复。
    extras = torch.load(ckpt_dir / "rank0_extras.pt", weights_only=False)
    fresh_sched.load_state_dict(extras["scheduler"])
    assert extras["global_step"] == manifest.global_step
    assert extras["next_rollout_id"] == manifest.next_rollout_id

    if rank == 0:
        print(
            "PASSED: restored DCP checkpoint "
            f"saved_world={manifest.world_size} restore_world={world_size} "
            f"reshard={'yes' if world_size != manifest.world_size else 'no'} "
            f"step={extras['global_step']} next_rollout_id={extras['next_rollout_id']}"
        )
    # 等待所有 rank 完成恢复验证，再统一销毁 NCCL 通信组。
    dist.barrier()
    dist.destroy_process_group()


def main() -> None:
    args = parse_args()
    torch, dist, local_rank, rank, world_size, mesh = _init()
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "save":
        _save(torch, dist, local_rank, rank, world_size, mesh, args.ckpt_dir)
    else:
        _load(torch, dist, local_rank, rank, world_size, mesh, args.ckpt_dir, args.allow_reshard)


if __name__ == "__main__":
    main()
