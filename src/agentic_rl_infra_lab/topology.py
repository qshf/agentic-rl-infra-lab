"""Conceptual rank topology used before relying on Megatron's rank generator."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product


DIMENSIONS = ("dp", "tp", "pp", "cp", "ep")


@dataclass(frozen=True)
class ParallelTopology:
    """A deterministic educational layout; it is not Megatron's rank ordering."""

    dp: int = 1
    tp: int = 1
    pp: int = 1
    cp: int = 1
    ep: int = 1

    def __post_init__(self) -> None:
        if any(getattr(self, dimension) < 1 for dimension in DIMENSIONS):
            raise ValueError("every parallel dimension must be at least one")

    @property
    def world_size(self) -> int:
        result = 1
        for dimension in DIMENSIONS:
            result *= getattr(self, dimension)
        return result

    def coordinates(self) -> list[tuple[int, int, int, int, int]]:
        return list(product(*(range(getattr(self, dimension)) for dimension in DIMENSIONS)))

    def coordinate_of(self, rank: int) -> dict[str, int]:
        if not 0 <= rank < self.world_size:
            raise ValueError(f"rank {rank} is outside world size {self.world_size}")
        return dict(zip(DIMENSIONS, self.coordinates()[rank]))

    def groups(self, dimension: str) -> list[list[int]]:
        """Return communication groups that vary only along ``dimension``."""

        if dimension not in DIMENSIONS:
            raise ValueError(f"unknown dimension {dimension!r}")
        buckets: dict[tuple[int, ...], list[int]] = {}
        for rank, coordinate in enumerate(self.coordinates()):
            key = tuple(value for index, value in enumerate(coordinate) if DIMENSIONS[index] != dimension)
            buckets.setdefault(key, []).append(rank)
        return [buckets[key] for key in sorted(buckets)]

    def describe(self) -> str:
        lines = [f"world_size={self.world_size} = " + " * ".join(f"{name.upper()}={getattr(self, name)}" for name in DIMENSIONS)]
        for rank in range(self.world_size):
            coordinate = self.coordinate_of(rank)
            lines.append("rank {}: {}".format(rank, ", ".join(f"{name}={coordinate[name]}" for name in DIMENSIONS)))
        for dimension in DIMENSIONS:
            lines.append(f"{dimension.upper()} groups: {self.groups(dimension)}")
        return "\n".join(lines)
