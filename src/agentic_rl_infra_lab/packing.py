"""V7 data-contract lab for variable-length RL trajectories.

This module mirrors the metadata shape used by slime's FSDP packing utility:
flat tokens, reset position ids, and cumulative sequence lengths.  It is
deliberately framework-free.  It proves data and objective invariants, not
varlen-attention correctness; a real model must consume ``cu_seqlens`` before
this can become a GPU performance path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PackedBatch:
    """A flat group of independent sequences plus the boundaries between them."""

    tokens: list[int]
    loss_masks: list[int]
    old_log_probs: list[float] | None
    advantages: list[float] | None
    returns: list[float] | None
    rollout_policy_version: int | None
    position_ids: list[int]
    cu_seqlens: list[int]
    rewards: list[float]
    source_indices: list[int]
    token_budget: int


def _validate_sample(sample: dict[str, Any]) -> None:
    tokens = sample["tokens"]
    mask = sample["loss_mask"]
    if not tokens:
        raise ValueError("empty sequences cannot be packed")
    if len(tokens) != len(mask):
        raise ValueError("tokens and loss_mask must have identical lengths")
    if any(value not in (0, 1) for value in mask):
        raise ValueError("loss_mask must contain only 0 or 1")
    for name in ("old_log_probs", "advantages", "returns"):
        values = sample.get(name)
        if values is not None and len(values) != len(tokens):
            raise ValueError(f"{name} must be None or align with tokens")
    if "rollout_policy_version" in sample:
        version = sample["rollout_policy_version"]
        if not isinstance(version, int) or version < 0:
            raise ValueError("rollout_policy_version must be a non-negative integer")
    if "reward" not in sample:
        raise ValueError("each trajectory needs a reward or advantage")


def pack_sequences(samples: list[dict[str, Any]], token_budget: int) -> list[PackedBatch]:
    """将多个轨迹按 token 预算分组，并拼接为长度尽量平衡的扁平缓冲区。

    根据 token 预算计算分包数量，再通过确定性的最长处理时间优先（LPT）策略
    平衡各包的序列长度。单条序列即使超出预算也会完整保留在一个包中，避免截断
    RL 轨迹而破坏其 log-prob 和奖励数据。
    """

    # token 预算必须为正数，才能计算有效的分包数量。
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    # 空输入无需创建 PackedBatch。
    if not samples:
        return []

    # 先校验每条轨迹的字段及各序列字段的长度是否一致。
    for sample in samples:
        _validate_sample(sample)

    # 同一个 learner batch 中的 old_log_probs 必须全部存在或全部不存在。
    has_old_log_probs = [sample.get("old_log_probs") is not None for sample in samples]
    if any(has_old_log_probs) and not all(has_old_log_probs):
        raise ValueError("a packed learner batch cannot mix present and absent old_log_probs")
    optional_fields = ("advantages", "returns")
    field_presence = {
        name: [sample.get(name) is not None for sample in samples] for name in optional_fields
    }
    for name, present in field_presence.items():
        if any(present) and not all(present):
            raise ValueError(f"a packed learner batch cannot mix present and absent {name}")
    has_policy_versions = ["rollout_policy_version" in sample for sample in samples]
    if any(has_policy_versions) and not all(has_policy_versions):
        raise ValueError("a packed learner batch cannot mix present and absent rollout_policy_version")
    policy_versions = {sample["rollout_policy_version"] for sample in samples} if all(has_policy_versions) else set()
    if len(policy_versions) > 1:
        raise ValueError(f"packed learner batch mixes rollout policy versions: {sorted(policy_versions)}")

    # 根据总 token 数估算所需包数；至少保留一个包。
    lengths = [len(sample["tokens"]) for sample in samples]
    num_packs = max(1, math.ceil(sum(lengths) / token_budget))
    # packs 保存原始样本索引，pack_lengths 记录每个包当前的 token 总数。
    packs: list[list[int]] = [[] for _ in range(num_packs)]
    pack_lengths = [0] * num_packs

    # 按长度从大到小依次放入当前最短的包；索引用于打破平局，确保结果可复现。
    for index in sorted(range(len(samples)), key=lambda item: (-lengths[item], item)):
        destination = min(range(num_packs), key=lambda item: (pack_lengths[item], item))
        packs[destination].append(index)
        pack_lengths[destination] += lengths[index]

    result = []
    for indices in packs:
        # 按输入顺序拼接，保持每个包内样本来源的顺序稳定。
        indices.sort()

        # 初始化当前包的各项扁平数据及序列边界。
        flat_tokens: list[int] = []
        flat_masks: list[int] = []
        flat_old_log_probs: list[float] = []
        flat_advantages: list[float] = []
        flat_returns: list[float] = []
        flat_position_ids: list[int] = []
        cu_seqlens = [0]  # 每条序列在扁平 token 缓冲区中的累计结束位置。
        rewards = []
        for index in indices:
            sample = samples[index]
            sequence = sample["tokens"]

            # 依次拼接 token、训练掩码和可选的旧策略 log-prob。
            flat_tokens.extend(sequence)
            flat_masks.extend(sample["loss_mask"])
            if has_old_log_probs[0]: # 只有当所有样本都提供了旧策略 log-prob 时才拼接。
                flat_old_log_probs.extend(sample["old_log_probs"])
            if field_presence["advantages"][0]:
                flat_advantages.extend(sample["advantages"])
            if field_presence["returns"][0]:
                flat_returns.extend(sample["returns"])

            # 每条原始序列的位置编号从 0 重新开始。
            flat_position_ids.extend(range(len(sequence)))
            # 记录该序列在扁平缓冲区中的结束边界，供变长序列还原或 attention 使用。
            cu_seqlens.append(cu_seqlens[-1] + len(sequence))
            rewards.append(float(sample["reward"]))

        # 将当前分包的扁平数据和元数据封装为一个 PackedBatch。
        result.append(
            PackedBatch(
                tokens=flat_tokens,
                loss_masks=flat_masks,
                old_log_probs=flat_old_log_probs if has_old_log_probs[0] else None,
                advantages=flat_advantages if field_presence["advantages"][0] else None,
                returns=flat_returns if field_presence["returns"][0] else None,
                rollout_policy_version=next(iter(policy_versions)) if policy_versions else None,
                position_ids=flat_position_ids,
                cu_seqlens=cu_seqlens,
                rewards=rewards,
                source_indices=indices,
                token_budget=token_budget,
            )
        )
    return result


def unpack_sequences(packed: PackedBatch) -> list[dict[str, Any]]:
    """Restore independent trajectories from a packed buffer."""

    restored = []
    for slot, source_index in enumerate(packed.source_indices):
        start, end = packed.cu_seqlens[slot : slot + 2]
        old_log_probs = None if packed.old_log_probs is None else packed.old_log_probs[start:end]
        advantages = None if packed.advantages is None else packed.advantages[start:end]
        returns = None if packed.returns is None else packed.returns[start:end]
        sample = {
            "tokens": packed.tokens[start:end],
            "loss_mask": packed.loss_masks[start:end],
            "old_log_probs": old_log_probs,
            "advantages": advantages,
            "returns": returns,
            "reward": packed.rewards[slot],
            "source_index": source_index,
        }
        if packed.rollout_policy_version is not None:
            sample["rollout_policy_version"] = packed.rollout_policy_version
        restored.append(sample)
    return restored


def packing_stats(samples: list[dict[str, Any]], packed_batches: list[PackedBatch]) -> dict[str, float | int]:
    """Report only quantities whose meaning survives variable sequence lengths."""

    lengths = [len(sample["tokens"]) for sample in samples]
    total_tokens = sum(lengths)
    dense_tokens = len(samples) * max(lengths) if lengths else 0
    packed_tokens = sum(len(batch.tokens) for batch in packed_batches)
    return {
        "samples": len(samples),
        "packed_batches": len(packed_batches),
        "real_tokens": total_tokens,
        "dense_tokens": dense_tokens,
        "padding_tokens_avoided": dense_tokens - total_tokens,
        "packed_tokens": packed_tokens,
        "data_roundtrip_ok": int(total_tokens == packed_tokens),
    }


def sample_policy_objective(
    current_log_probs: list[float],
    old_log_probs: list[float],
    loss_mask: list[int],
    advantage: float,
    clip_epsilon: float = 0.2,
) -> float:
    """Return a PPO/GRPO-style objective for one sequence, before negation.

    Scores align with ``tokens``.  Index zero has no predecessor and is skipped,
    matching causal-LM log-prob alignment.  The mean is per sample, which is the
    invariant packing must preserve for the current project.
    """

    if not (len(current_log_probs) == len(old_log_probs) == len(loss_mask)):
        raise ValueError("scores and loss_mask must align")
    values = []
    for current, old, mask in zip(current_log_probs[1:], old_log_probs[1:], loss_mask[1:]):
        if not mask:
            continue
        ratio = math.exp(current - old)
        clipped = min(max(ratio, 1 - clip_epsilon), 1 + clip_epsilon)
        values.append(min(ratio * advantage, clipped * advantage))
    if not values:
        return 0.0
    return sum(values) / len(values)


def batch_policy_objective(samples: list[dict[str, Any]], current_scores: list[list[float]]) -> float:
    """Mean of per-sample objectives; used to test packing does not reweight data."""

    if len(samples) != len(current_scores):
        raise ValueError("one score sequence is required per sample")
    objectives = [
        sample_policy_objective(
            current_scores[index],
            sample["old_log_probs"],
            sample["loss_mask"],
            float(sample["reward"]),
        )
        for index, sample in enumerate(samples)
    ]
    return sum(objectives) / len(objectives) if objectives else 0.0
