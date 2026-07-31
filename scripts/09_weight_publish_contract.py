"""Run the V12 versioned weight-publication contract experiment without a GPU."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.weight_publishing import (
    ParameterSpec,
    RolloutReplica,
    WeightPublisher,
    plan_parameter_buckets,
)


def main() -> None:
    parameters = (
        ParameterSpec("embed.weight", 12),
        ParameterSpec("layers.0.weight", 8),
        ParameterSpec("layers.1.weight", 8),
        ParameterSpec("lm_head.weight", 4),
    )
    buckets = plan_parameter_buckets(parameters, max_bucket_bytes=16)
    publisher = WeightPublisher(
        parameters=parameters,
        replicas=(RolloutReplica("engine-0"), RolloutReplica("engine-1")),
    )
    version = publisher.next_version

    for bucket_index, bucket in enumerate(buckets):
        print(f"bucket={bucket_index} bytes={sum(item.bytes for item in bucket)} names={[item.name for item in bucket]}")
        publisher.stage_bucket("engine-0", version, bucket)
    try:
        publisher.commit(version)
    except RuntimeError:
        pass
    else:
        raise AssertionError("incomplete publication must not activate a new version")
    assert [replica.active_version for replica in publisher.replicas] == [0, 0]

    for bucket in buckets:
        publisher.stage_bucket("engine-1", version, bucket)
    publisher.commit(version)
    assert publisher.active_version == 1
    assert [replica.active_version for replica in publisher.replicas] == [1, 1]
    print("PASSED: incomplete versions stay inactive; complete versions activate atomically.")


if __name__ == "__main__":
    main()
