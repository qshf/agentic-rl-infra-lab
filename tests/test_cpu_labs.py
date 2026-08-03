from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.metrics import IterationMetrics
from agentic_rl_infra_lab.batch_planning import plan_fixed_size_data_parallel_batch
from agentic_rl_infra_lab.checkpointing import (
    CheckpointManifest,
    read_manifest,
    validate_restore_world_size,
    write_manifest,
)
from agentic_rl_infra_lab.learner_contract import LearnerSample, require_single_rollout_policy_version
from agentic_rl_infra_lab.learner_metrics import LearnerTrace, summarize_learner_traces
from agentic_rl_infra_lab.packing import batch_policy_objective, pack_sequences, unpack_sequences
from agentic_rl_infra_lab.prompt_trajectory import build_prompt_answer_trajectory
from agentic_rl_infra_lab.topology import ParallelTopology
from agentic_rl_infra_lab.weight_publishing import (
    ParameterSpec,
    RolloutReplica,
    WeightPublisher,
    plan_parameter_buckets,
)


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


def test_learner_contract_shifts_all_token_aligned_fields_together() -> None:
    sample = LearnerSample.from_token_aligned(
        tokens=[10, 11, 12, 13],
        loss_mask=[0, 1, 0, 1],
        old_log_probs=[0.0, -1.0, -2.0, -3.0],
        advantages=[0.0, 0.5, 0.0, 0.5],
        rollout_policy_version=4,
    )
    assert sample.targets == (11, 12, 13)
    assert sample.target_mask == (1, 0, 1)
    assert sample.old_log_probs == (-1.0, -2.0, -3.0)
    assert sample.advantages == (0.5, 0.0, 0.5)
    assert sample.trainable_target_indices == (0, 2)
    assert require_single_rollout_policy_version([sample]) == 4


def test_fixed_size_dp_plan_preserves_samples_and_accumulation_steps() -> None:
    lengths = [5, 11, 4, 9, 3, 8, 6, 7]
    plan = plan_fixed_size_data_parallel_batch(lengths, dp_size=2, micro_batch_size=2)
    assert plan.local_batch_size == 4
    assert plan.gradient_accumulation_steps == 2
    assert sorted(index for rank in plan.microbatches for batch in rank for index in batch) == list(range(8))
    assert all(len(partition) == 4 for partition in plan.dp_partitions)
    assert max(plan.dp_token_loads) - min(plan.dp_token_loads) <= max(lengths)


def test_weight_publication_activates_only_after_all_replicas_stage_every_bucket() -> None:
    parameters = (ParameterSpec("a", 8), ParameterSpec("b", 8), ParameterSpec("c", 4))
    buckets = plan_parameter_buckets(parameters, max_bucket_bytes=12)
    publisher = WeightPublisher(parameters, (RolloutReplica("one"), RolloutReplica("two")))
    version = publisher.next_version
    for bucket in buckets:
        publisher.stage_bucket("one", version, bucket)
    try:
        publisher.commit(version)
    except RuntimeError:
        pass
    else:
        raise AssertionError("incomplete publication should not commit")
    assert [replica.active_version for replica in publisher.replicas] == [0, 0]
    for bucket in buckets:
        publisher.stage_bucket("two", version, bucket)
    publisher.commit(version)
    assert publisher.active_version == 1
    assert [replica.active_version for replica in publisher.replicas] == [1, 1]


def test_checkpoint_manifest_round_trip_and_reshard_guard(tmp_path: Path) -> None:
    manifest = CheckpointManifest(1, 12, 5, 2, ("model", "optimizer", "scheduler", "rng"))
    path = tmp_path / "checkpoint" / "manifest.json"
    write_manifest(path, manifest)
    assert read_manifest(path) == manifest
    validate_restore_world_size(manifest, 2, allow_reshard=False)
    try:
        validate_restore_world_size(manifest, 4, allow_reshard=False)
    except ValueError:
        pass
    else:
        raise AssertionError("world-size changes require a reshard policy")


def test_learner_trace_uses_total_tokens_over_total_seconds() -> None:
    traces = [
        LearnerTrace(0, 1, 2, 2, 100, 40, 0.1, 0.1, 0.6, 0.2, 0.3),
        LearnerTrace(1, 2, 3, 2, 200, 80, 0.2, 0.2, 1.2, 0.4, 0.6),
    ]
    summary = summarize_learner_traces(traces)
    assert traces[0].learner_update_seconds == 1.0
    assert traces[0].learner_end_to_end_seconds == 1.3
    assert summary["model_tokens_per_update_second"] == 100.0
    assert abs(summary["trainable_tokens_per_compute_second"] - 50.0) < 1e-12


class _RecordingTokenizer:
    def __init__(self) -> None:
        self.calls: list[tuple[list[dict[str, str]], dict]] = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "<system>" + messages[0]["content"] + "</system><user>" + messages[1]["content"] + "</user><assistant>"

    def encode(self, text, *, add_special_tokens=True):
        return [1000 + byte for byte in text.encode("utf-8")]


def test_formal_prompt_uses_chat_template_and_preserves_segment_ownership() -> None:
    tokenizer = _RecordingTokenizer()
    trajectory = build_prompt_answer_trajectory(
        tokenizer,
        question="介绍你自己",
        answer="我是助手。",
        rollout_policy_version=3,
    )

    assert len(tokenizer.calls) == 1
    messages, kwargs = tokenizer.calls[0]
    assert [message["role"] for message in messages] == ["system", "user"]
    assert kwargs["add_generation_prompt"] is True
    assert kwargs["tokenize"] is False
    assert [segment.kind for segment in trajectory.segments] == ["prompt", "answer"]
    assert [segment.loss_mask for segment in trajectory.segments] == [0, 1]
    assert len(trajectory.tokens) == len(trajectory.loss_mask)
    assert trajectory.loss_mask[0] == 0
    assert trajectory.trainable_token_count > 0


def test_formal_trajectory_matches_learner_and_packing_contracts() -> None:
    # Algorithm-side signals arrive already collected in the token-aligned
    # layout (index 0 is the placeholder); the builder stores them verbatim.
    tokenizer = _RecordingTokenizer()
    probe = build_prompt_answer_trajectory(
        tokenizer, question="介绍你自己", answer="我是助手。", rollout_policy_version=3
    )
    token_count = len(probe.tokens)
    old_log_probs = [0.0] + [-0.1] * (token_count - 1)
    advantages = [0.0] + [0.5] * (token_count - 1)
    returns = [0.0] + [0.5] * (token_count - 1)

    trajectory = build_prompt_answer_trajectory(
        tokenizer,
        question="介绍你自己",
        answer="我是助手。",
        rollout_policy_version=3,
        old_log_probs=old_log_probs,
        advantages=advantages,
        returns=returns,
        reward=1.0,
    )
    sample = trajectory.to_learner_sample()
    assert sample.trainable_tokens == trajectory.trainable_token_count - trajectory.loss_mask[0]
    assert len(sample.targets) == token_count - 1
    assert sample.old_log_probs == tuple(old_log_probs[1:])
    assert sample.advantages == tuple(advantages[1:])
    assert sample.returns == tuple(returns[1:])

    packed = pack_sequences([trajectory.as_packing_sample()], token_budget=token_count)
    restored = unpack_sequences(packed[0])[0]
    assert restored["tokens"] == list(trajectory.tokens)
    assert restored["loss_mask"] == list(trajectory.loss_mask)
    assert restored["old_log_probs"] == old_log_probs
    assert restored["advantages"] == advantages
    assert restored["returns"] == returns
    assert restored["rollout_policy_version"] == 3
    assert restored["reward"] == 1.0


def test_answer_token_ids_channel_keeps_collected_log_probs_aligned() -> None:
    # A rollout passes the exact sampled token ids so the collected sampling
    # log-probs stay aligned to the answer segment instead of being re-encoded.
    tokenizer = _RecordingTokenizer()
    sampled_ids = [4001, 4002, 4003]
    sampled_log_probs = [-0.5, -1.5, -0.7]
    probe = build_prompt_answer_trajectory(
        tokenizer, question="hi", answer="unused", rollout_policy_version=2, answer_token_ids=sampled_ids
    )
    prompt_len = probe.segments[0].end
    old_log_probs = [0.0] * prompt_len + sampled_log_probs

    trajectory = build_prompt_answer_trajectory(
        tokenizer,
        question="hi",
        answer="unused-when-ids-given",
        rollout_policy_version=2,
        old_log_probs=old_log_probs,
        answer_token_ids=sampled_ids,
        reward=1.0,
    )
    answer_segment = trajectory.segments[1]
    assert list(trajectory.tokens[answer_segment.start : answer_segment.end]) == sampled_ids
    sample = trajectory.to_learner_sample()
    # The first answer token's target-aligned log-prob is the value recorded at
    # sampling time, not a re-encoded placeholder.
    assert sample.old_log_probs[answer_segment.start - 1] == sampled_log_probs[0]




def test_learner_abi_rejects_invalid_token_zero_and_misaligned_optional_fields() -> None:
    try:
        LearnerSample.from_token_aligned(
            tokens=[1, 2, 3],
            loss_mask=[1, 1, 1],
            rollout_policy_version=1,
        )
    except ValueError as exc:
        assert "loss_mask[0]" in str(exc)
    else:
        raise AssertionError("token zero must be a non-trainable placeholder")

    try:
        LearnerSample.from_token_aligned(
            tokens=[1, 2, 3],
            loss_mask=[0, 1, 1],
            old_log_probs=[0.0, -0.1],
            rollout_policy_version=1,
        )
    except ValueError as exc:
        assert "old_log_probs" in str(exc)
    else:
        raise AssertionError("optional target fields must align before shifting")


def test_packing_rejects_mixed_rollout_policy_versions() -> None:
    samples = [
        {"tokens": [1, 2], "loss_mask": [0, 1], "reward": 1.0, "rollout_policy_version": 1},
        {"tokens": [3, 4], "loss_mask": [0, 1], "reward": 0.0, "rollout_policy_version": 2},
    ]
    try:
        pack_sequences(samples, token_budget=8)
    except ValueError as exc:
        assert "policy versions" in str(exc)
    else:
        raise AssertionError("mixed rollout policy versions must be rejected")
