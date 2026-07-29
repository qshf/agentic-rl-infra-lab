from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.metrics import IterationMetrics
from agentic_rl_infra_lab.packing import batch_policy_objective, pack_sequences, unpack_sequences
from agentic_rl_infra_lab.topology import ParallelTopology


def test_packing_round_trip_and_per_sample_objective() -> None:
    samples = [
        {"tokens": [1, 2, 3], "loss_mask": [0, 1, 1], "old_log_probs": [0.0, -1.0, -1.0], "reward": 1.0},
        {"tokens": [4, 5, 6, 7], "loss_mask": [0, 0, 1, 1], "old_log_probs": [0.0, -1.0, -1.0, -1.0], "reward": -1.0},
    ]
    scores = [[0.0, -0.9, -1.1], [0.0, -1.1, -0.8, -1.2]]
    packed = pack_sequences(samples, token_budget=4)
    restored = sorted(
        (sample for batch in packed for sample in unpack_sequences(batch)), key=lambda item: item["source_index"]
    )
    assert [sample["tokens"] for sample in restored] == [sample["tokens"] for sample in samples]
    assert batch_policy_objective(samples, scores) == batch_policy_objective(restored, scores)


def test_topology_groups_are_the_expected_2d_mesh() -> None:
    topology = ParallelTopology(dp=2, tp=2)
    assert topology.world_size == 4
    assert topology.groups("dp") == [[0, 2], [1, 3]]
    assert topology.groups("tp") == [[0, 1], [2, 3]]


def test_iteration_metrics_keep_denominators_explicit() -> None:
    record = IterationMetrics(
        rollout_id=3,
        rollout_policy_version=10,
        trainer_policy_version=12,
        prompt_tokens=20,
        completion_tokens=40,
        trainable_tokens=25,
        generation_seconds=2.0,
        tool_wait_seconds=1.0,
        train_forward_backward_seconds=4.0,
        optimizer_seconds=1.0,
        weight_sync_seconds=0.5,
        packed_tokens=900,
        token_budget=1000,
    ).to_dict()
    assert record["generation_tokens_per_second"] == 20.0
    assert record["trainable_tokens_per_second"] == 5.0
    assert record["policy_version_gap"] == 2
    assert record["packing_fill_ratio"] == 0.9
