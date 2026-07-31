"""Portable metadata contract around distributed learner checkpoints."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


REQUIRED_COMPONENTS = frozenset({"model", "optimizer", "scheduler", "rng"})


@dataclass(frozen=True)
class CheckpointManifest:
    """State that makes a learner checkpoint resumable rather than merely loadable."""

    schema_version: int
    global_step: int
    next_rollout_id: int
    world_size: int
    components: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"unsupported checkpoint schema version: {self.schema_version}")
        if self.global_step < 0 or self.next_rollout_id < 0:
            raise ValueError("global_step and next_rollout_id must be non-negative")
        if self.world_size <= 0:
            raise ValueError("world_size must be positive")
        if len(set(self.components)) != len(self.components):
            raise ValueError("checkpoint components must be unique")
        missing = REQUIRED_COMPONENTS.difference(self.components)
        if missing:
            raise ValueError(f"checkpoint is missing resumability components: {sorted(missing)}")

    def to_dict(self) -> dict[str, int | list[str]]:
        data = asdict(self)
        data["components"] = list(self.components)
        return data

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> CheckpointManifest:
        return cls(
            schema_version=int(data["schema_version"]),
            global_step=int(data["global_step"]),
            next_rollout_id=int(data["next_rollout_id"]),
            world_size=int(data["world_size"]),
            components=tuple(str(component) for component in data["components"]),
        )


def write_manifest(path: Path, manifest: CheckpointManifest) -> None:
    """Atomically publish metadata only after all distributed checkpoint shards are durable."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary_path.replace(path)


def read_manifest(path: Path) -> CheckpointManifest:
    """Read and validate a completed checkpoint manifest."""

    return CheckpointManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))


def validate_restore_world_size(
    manifest: CheckpointManifest, target_world_size: int, *, allow_reshard: bool
) -> None:
    """Reject topology changes unless the tensor checkpoint backend can reshard them."""

    if target_world_size <= 0:
        raise ValueError("target_world_size must be positive")
    if target_world_size != manifest.world_size and not allow_reshard:
        raise ValueError(
            f"checkpoint was written with world_size={manifest.world_size}; "
            "restoring with a different world size requires a reshard-capable backend"
        )
