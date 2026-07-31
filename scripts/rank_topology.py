"""打印并行拓扑结构，可选择创建真实的 NCCL 进程组。

这个脚本用于可视化和测试分布式训练的并行拓扑配置。
支持两种模式：
1. dry-run 模式：只打印拓扑结构的概念性布局
2. 实际运行模式：在真实的分布式环境中创建 NCCL 进程组并验证通信
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# 将项目 src 目录添加到 Python 路径
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.topology import DIMENSIONS, ParallelTopology


def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    为每个并行维度（如 dp, tp, pp 等）创建参数，默认值为 1。
    --dry-run 标志用于只打印拓扑而不实际初始化分布式环境。
    """
    parser = argparse.ArgumentParser()
    for dimension in DIMENSIONS:
        parser.add_argument(f"--{dimension}", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="只打印概念性布局，不初始化 NCCL")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # 根据命令行参数构建并行拓扑对象
    topology = ParallelTopology(**{dimension: getattr(args, dimension) for dimension in DIMENSIONS})

    # dry-run 模式：只打印拓扑描述
    if args.dry_run:
        print(topology.describe())
        return

    # 实际运行模式：初始化分布式环境并创建进程组
    import torch
    import torch.distributed as dist

    # 从环境变量获取本地 rank（由 torchrun 设置）
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    # 初始化 NCCL 进程组
    dist.init_process_group("nccl", device_id=local_rank)
    rank = dist.get_rank()
    world_size = dist.get_world_size()

    # 验证拓扑配置的 world_size 与 torchrun 启动的进程数一致
    if topology.world_size != world_size:
        raise ValueError(f"拓扑需要 {topology.world_size} 个 ranks，但 torchrun 创建了 {world_size} 个")

    # 只在 rank 0 打印拓扑描述
    if rank == 0:
        print(topology.describe())

    # 每个 rank 必须以相同的顺序创建所有的进程组（NCCL 要求）
    own_groups = {}
    for dimension in DIMENSIONS:
        # 遍历这个维度的所有进程组
        for members in topology.groups(dimension):
            # 创建 NCCL 进程组
            group = dist.new_group(ranks=members, backend="nccl")
            # 如果当前 rank 在这个组内，保存组信息
            if rank in members:
                own_groups[dimension] = (members, group)

    # 测试每个进程组的通信：使用 all_reduce 验证
    for k, (members, group) in own_groups.items():
        print(f"rank {rank} own_groups: {k}={members}")

    for dimension, (members, group) in own_groups.items():
        # 将当前 rank 作为值
        value = torch.tensor(float(rank), device="cuda")
        # all_reduce 求和：结果应该等于组内所有 rank 的和
        dist.all_reduce(value, group=group)
        expected = sum(members)
        assert value.item() == expected, f"{dimension} 集合通信不匹配: {value.item()} != {expected}"
        print(f"rank {rank}: {dimension.upper()} group={members}, all_reduce(rank)={value.item():.0f}")

    # 等待所有 ranks 完成测试
    dist.barrier()
    if rank == 0:
        print("通过：所有概念性进程组都成功实例化为 NCCL 集合通信。")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
