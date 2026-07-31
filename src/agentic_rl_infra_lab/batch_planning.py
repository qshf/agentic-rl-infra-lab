"""Deterministic sample-count-preserving plans for learner data-parallel work."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


def _balanced_partitions(
    sequence_lengths: Sequence[int], partition_count: int, items_per_partition: int
) -> tuple[tuple[int, ...], ...]:
    """Assign equal sample counts while greedily minimizing each partition's token load."""

    partitions: list[list[int]] = [[] for _ in range(partition_count)]
    token_loads = [0] * partition_count
    for index in sorted(range(len(sequence_lengths)), key=lambda item: (-sequence_lengths[item], item)):
        eligible = [slot for slot in range(partition_count) if len(partitions[slot]) < items_per_partition]
        destination = min(eligible, key=lambda slot: (token_loads[slot], slot))
        partitions[destination].append(index)
        token_loads[destination] += sequence_lengths[index]
    return tuple(tuple(sorted(partition)) for partition in partitions)


@dataclass(frozen=True)
class DataParallelBatchPlan:
    """A fixed-size learner batch split into balanced DP-rank microbatches."""

    sequence_lengths: tuple[int, ...]
    dp_partitions: tuple[tuple[int, ...], ...]
    microbatches: tuple[tuple[tuple[int, ...], ...], ...]
    micro_batch_size: int

    @property
    def dp_size(self) -> int:
        return len(self.dp_partitions)

    @property
    def local_batch_size(self) -> int:
        return len(self.dp_partitions[0])

    @property
    def gradient_accumulation_steps(self) -> int:
        return len(self.microbatches[0])

    @property
    def dp_token_loads(self) -> tuple[int, ...]:
        return tuple(sum(self.sequence_lengths[index] for index in partition) for partition in self.dp_partitions)

    def validate(self) -> None:
        if not self.sequence_lengths or any(length <= 0 for length in self.sequence_lengths):
            raise ValueError("sequence_lengths must be non-empty positive integers")
        if any(len(partition) != self.local_batch_size for partition in self.dp_partitions):
            raise ValueError("every DP rank must receive the same number of samples")
        if any(len(rank_microbatches) != self.gradient_accumulation_steps for rank_microbatches in self.microbatches):
            raise ValueError("every DP rank must execute the same accumulation step count")
        if any(len(batch) != self.micro_batch_size for rank in self.microbatches for batch in rank):
            raise ValueError("every microbatch must have the configured sample count")
        assigned = [index for rank in self.microbatches for batch in rank for index in batch]
        if sorted(assigned) != list(range(len(self.sequence_lengths))):
            raise ValueError("each sample must appear in exactly one microbatch")


def plan_fixed_size_data_parallel_batch(
    sequence_lengths: Sequence[int], dp_size: int, micro_batch_size: int
) -> DataParallelBatchPlan:
    """Create a plan with equal per-rank sample counts and accumulation steps.

    This is the fixed-size path. Dynamic token batches require an explicit
    denominator/empty-step policy and are deliberately not inferred here.
    """

    if dp_size <= 0 or micro_batch_size <= 0:
        raise ValueError("dp_size and micro_batch_size must be positive")
    if not sequence_lengths or any(length <= 0 for length in sequence_lengths):
        raise ValueError("sequence_lengths must be non-empty positive integers")
    global_batch_size = len(sequence_lengths)
    if global_batch_size % dp_size:
        raise ValueError("global batch size must be divisible by dp_size")
    local_batch_size = global_batch_size // dp_size
    if local_batch_size % micro_batch_size:
        raise ValueError("local batch size must be divisible by micro_batch_size")

    dp_partitions = _balanced_partitions(sequence_lengths, dp_size, local_batch_size)
    microbatches = tuple(
        _balanced_partitions(
            [sequence_lengths[index] for index in partition],
            local_batch_size // micro_batch_size,
            micro_batch_size,
        )
        for partition in dp_partitions
    )
    # Inner partitions use rank-local offsets; restore global sample indices.
    global_microbatches = tuple(
        tuple(tuple(partition[index] for index in batch) for batch in rank_microbatches)
        for partition, rank_microbatches in zip(dp_partitions, microbatches, strict=True)
    )
    plan = DataParallelBatchPlan(
        sequence_lengths=tuple(sequence_lengths),
        dp_partitions=dp_partitions,
        microbatches=global_microbatches,
        micro_batch_size=micro_batch_size,
    )
    plan.validate()
    return plan
