"""Conceptual rank topology used before relying on Megatron's rank generator."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product


DIMENSIONS = ("dp", "tp", "pp", "cp", "ep")


@dataclass(frozen=True)
class ParallelTopology:
    """确定性的教学拓扑布局；这不是 Megatron 的 rank 排序方式。

    定义了一个 N 维并行拓扑，其中每个 rank 被映射到一个 (dp, tp, pp, cp, ep) 坐标。
    通过笛卡尔积生成所有 rank 的坐标，使得 rank 的分配是确定性和可预测的。

    并行维度说明：
    - dp: Data Parallelism (数据并行)
    - tp: Tensor Parallelism (张量并行)
    - pp: Pipeline Parallelism (流水线并行)
    - cp: Context Parallelism (上下文并行)
    - ep: Expert Parallelism (专家并行，用于 MoE 模型)
    """

    dp: int = 1  # 数据并行度
    tp: int = 1  # 张量并行度
    pp: int = 1  # 流水线并行度
    cp: int = 1  # 上下文并行度
    ep: int = 1  # 专家并行度

    def __post_init__(self) -> None:
        """验证所有并行维度至少为 1。"""
        if any(getattr(self, dimension) < 1 for dimension in DIMENSIONS):
            raise ValueError("每个并行维度必须至少为 1")

    @property
    def world_size(self) -> int:
        """计算总的进程数（world size）。

        world_size = dp * tp * pp * cp * ep
        这是所有并行维度的乘积。
        """
        result = 1
        for dimension in DIMENSIONS:
            result *= getattr(self, dimension)
        return result

    def coordinates(self) -> list[tuple[int, int, int, int, int]]:
        """生成所有 rank 的坐标。

        使用笛卡尔积生成所有可能的 (dp, tp, pp, cp, ep) 组合。
        例如，如果 dp=2, tp=2，其他为 1，则生成：
        [(0,0,0,0,0), (0,1,0,0,0), (1,0,0,0,0), (1,1,0,0,0)]

        返回的列表索引对应 rank 编号。
        """
        return list(product(*(range(getattr(self, dimension)) for dimension in DIMENSIONS)))

    def coordinate_of(self, rank: int) -> dict[str, int]:
        """返回指定 rank 的多维坐标。

        Args:
            rank: 进程的 rank 编号 (0 到 world_size-1)

        Returns:
            字典映射，例如 {'dp': 0, 'tp': 1, 'pp': 0, 'cp': 0, 'ep': 0}
        """
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} 超出 world size {self.world_size} 范围")
        return dict(zip(DIMENSIONS, self.coordinates()[rank]))

    def groups(self, dimension: str) -> list[list[int]]:
        """返回沿指定维度变化的通信组。

        一个通信组包含在其他所有维度上坐标相同，但在指定维度上坐标不同的所有 ranks。

        例如，对于 dp=2, tp=2 的拓扑（4 个 ranks）：
        - DP 组：[[0, 2], [1, 3]]  # tp 坐标相同的 ranks 组成 DP 组
        - TP 组：[[0, 1], [2, 3]]  # dp 坐标相同的 ranks 组成 TP 组

        Args:
            dimension: 并行维度名称 ('dp', 'tp', 'pp', 'cp', 'ep')

        Returns:
            进程组列表，每个组是一个 rank 列表
        """
        if dimension not in DIMENSIONS:
            raise ValueError(f"未知的维度 {dimension!r}")

        # 使用其他维度的坐标作为桶的键
        buckets: dict[tuple[int, ...], list[int]] = {}
        for rank, coordinate in enumerate(self.coordinates()):
            # 构建键：排除当前维度，保留其他维度的坐标
            key = tuple(value for index, value in enumerate(coordinate) if DIMENSIONS[index] != dimension)
            buckets.setdefault(key, []).append(rank)
        '''
        buckets = {
            (0, 0, 0, 0): [0, 1],
            (1, 0, 0, 0): [2, 3],
        }
        '''
        return [buckets[key] for key in sorted(buckets)]

    def describe(self) -> str:
        """生成拓扑的人类可读描述。

        包含：
        1. 总体配置 (world_size 和各维度大小)
        2. 每个 rank 的多维坐标
        3. 每个维度的通信组划分
        """
        lines = [f"world_size={self.world_size} = " + " * ".join(f"{name.upper()}={getattr(self, name)}" for name in DIMENSIONS)]

        # 打印每个 rank 的坐标
        for rank in range(self.world_size):
            coordinate = self.coordinate_of(rank)
            lines.append("rank {}: {}".format(rank, ", ".join(f"{name}={coordinate[name]}" for name in DIMENSIONS)))

        # 打印每个维度的通信组
        for dimension in DIMENSIONS:
            lines.append(f"{dimension.upper()} groups: {self.groups(dimension)}")

        return "\n".join(lines)
