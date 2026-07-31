"""CPU model of versioned learner-to-rollout weight publication."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence


@dataclass(frozen=True)
class ParameterSpec:
    """Transfer metadata for one fully materialized parameter tensor."""

    name: str
    bytes: int

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("parameter name cannot be empty")
        if self.bytes <= 0:
            raise ValueError("parameter bytes must be positive")


def plan_parameter_buckets(
    parameters: Sequence[ParameterSpec], max_bucket_bytes: int
) -> tuple[tuple[ParameterSpec, ...], ...]:
    """Keep parameter tensors intact while grouping them into bounded transfers."""

    if max_bucket_bytes <= 0:
        raise ValueError("max_bucket_bytes must be positive")
    if len({parameter.name for parameter in parameters}) != len(parameters):
        raise ValueError("parameter names must be unique")

    buckets: list[tuple[ParameterSpec, ...]] = []
    current: list[ParameterSpec] = []
    current_bytes = 0
    for parameter in parameters:
        if current and current_bytes + parameter.bytes > max_bucket_bytes:
            buckets.append(tuple(current))
            current = []
            current_bytes = 0
        current.append(parameter)
        current_bytes += parameter.bytes
    if current:
        buckets.append(tuple(current))
    return tuple(buckets)


@dataclass
class RolloutReplica:
    """A rollout engine that stages a complete next version before activation."""

    name: str
    active_version: int = 0
    _pending_version: int | None = field(default=None, init=False, repr=False)
    _staged_names: set[str] = field(default_factory=set, init=False, repr=False)

    def stage(self, version: int, parameters: Sequence[ParameterSpec]) -> None:
        if version != self.active_version + 1:
            raise ValueError(f"{self.name} cannot stage version {version} from active {self.active_version}")
        if self._pending_version not in (None, version):
            raise ValueError(f"{self.name} already has a different staged version")
        names = {parameter.name for parameter in parameters}
        if len(names) != len(parameters) or self._staged_names.intersection(names):
            raise ValueError(f"{self.name} received duplicate parameter data")
        self._pending_version = version
        self._staged_names.update(names)

    def is_ready(self, version: int, expected_names: set[str]) -> bool:
        return self._pending_version == version and self._staged_names == expected_names

    def activate(self, version: int, expected_names: set[str]) -> None:
        if not self.is_ready(version, expected_names):
            raise RuntimeError(f"{self.name} cannot activate incomplete version {version}")
        self.active_version = version
        self._pending_version = None
        self._staged_names.clear()


@dataclass
class WeightPublisher:
    """Coordinate an all-or-nothing publish across rollout replicas."""

    parameters: tuple[ParameterSpec, ...]
    replicas: tuple[RolloutReplica, ...]
    active_version: int = 0

    def __post_init__(self) -> None:
        if not self.parameters:
            raise ValueError("at least one parameter is required")
        if not self.replicas:
            raise ValueError("at least one rollout replica is required")
        if len({parameter.name for parameter in self.parameters}) != len(self.parameters):
            raise ValueError("parameter names must be unique")
        if any(replica.active_version != self.active_version for replica in self.replicas):
            raise ValueError("all replicas must start at the publisher active version")

    @property
    def expected_names(self) -> set[str]:
        return {parameter.name for parameter in self.parameters}

    @property
    def next_version(self) -> int:
        return self.active_version + 1

    def stage_bucket(self, replica_name: str, version: int, bucket: Sequence[ParameterSpec]) -> None:
        if version != self.next_version:
            raise ValueError(f"publisher expects version {self.next_version}, got {version}")
        if any(parameter.name not in self.expected_names for parameter in bucket):
            raise ValueError("bucket contains a parameter outside this publication")
        replica = next((item for item in self.replicas if item.name == replica_name), None)
        if replica is None:
            raise ValueError(f"unknown rollout replica: {replica_name}")
        replica.stage(version, bucket)

    def commit(self, version: int) -> None:
        if version != self.next_version:
            raise ValueError(f"publisher expects version {self.next_version}, got {version}")
        if not all(replica.is_ready(version, self.expected_names) for replica in self.replicas):
            raise RuntimeError("cannot publish until every rollout replica has staged every parameter")
        for replica in self.replicas:
            replica.activate(version, self.expected_names)
        self.active_version = version
