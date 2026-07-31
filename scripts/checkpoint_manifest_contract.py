"""Run the V13 checkpoint-metadata contract experiment without a GPU."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.checkpointing import (
    CheckpointManifest,
    read_manifest,
    validate_restore_world_size,
    write_manifest,
)


def main() -> None:
    manifest = CheckpointManifest(
        schema_version=1,
        global_step=42,
        next_rollout_id=9,
        world_size=2,
        components=("model", "optimizer", "scheduler", "rng"),
    )
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "iter_0000042" / "manifest.json"
        write_manifest(path, manifest)
        restored = read_manifest(path)

    assert restored == manifest
    validate_restore_world_size(restored, target_world_size=2, allow_reshard=False)
    try:
        validate_restore_world_size(restored, target_world_size=4, allow_reshard=False)
    except ValueError:
        pass
    else:
        raise AssertionError("topology changes require an explicit reshard policy")
    validate_restore_world_size(restored, target_world_size=4, allow_reshard=True)
    print("PASSED: checkpoint manifest preserves progress and guards topology changes.")


if __name__ == "__main__":
    main()
