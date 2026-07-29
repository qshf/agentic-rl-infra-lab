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
    old_log_probs = sample.get("old_log_probs")
    if old_log_probs is not None and len(old_log_probs) != len(tokens):
        raise ValueError("old_log_probs must be None or align with tokens")
    if "reward" not in sample:
        raise ValueError("each trajectory needs a reward or advantage")


def pack_sequences(samples: list[dict[str, Any]], token_budget: int) -> list[PackedBatch]:
    """Group trajectories into balanced flat buffers.

    The source implementation derives a number of packs from the token budget
    and balances sequence lengths across them.  Here the same high-level rule
    is implemented with deterministic longest-processing-time placement.  A
    single sequence longer than the budget is kept intact in its own pack:
    truncating an RL trajectory would invalidate its log-probs and reward.
    """

    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    if not samples:
        return []
    for sample in samples:
        _validate_sample(sample)

    has_old_log_probs = [sample.get("old_log_probs") is not None for sample in samples]
    if any(has_old_log_probs) and not all(has_old_log_probs):
        raise ValueError("a packed learner batch cannot mix present and absent old_log_probs")

    lengths = [len(sample["tokens"]) for sample in samples]
    num_packs = max(1, math.ceil(sum(lengths) / token_budget))
    packs: list[list[int]] = [[] for _ in range(num_packs)]
    pack_lengths = [0] * num_packs

    # Deterministic LPT balancing approximates slime's balanced partitioning.
    for index in sorted(range(len(samples)), key=lambda item: (-lengths[item], item)):
        destination = min(range(num_packs), key=lambda item: (pack_lengths[item], item))
        packs[destination].append(index)
        pack_lengths[destination] += lengths[index]

    result = []
    for indices in packs:
        indices.sort()
        flat_tokens: list[int] = []
        flat_masks: list[int] = []
        flat_old_log_probs: list[float] = []
        flat_position_ids: list[int] = []
        cu_seqlens = [0]
        rewards = []
        for index in indices:
            sample = samples[index]
            sequence = sample["tokens"]
            flat_tokens.extend(sequence)
            flat_masks.extend(sample["loss_mask"])
            if has_old_log_probs[0]:
                flat_old_log_probs.extend(sample["old_log_probs"])
            flat_position_ids.extend(range(len(sequence)))
            cu_seqlens.append(cu_seqlens[-1] + len(sequence))
            rewards.append(float(sample["reward"]))
        result.append(
            PackedBatch(
                tokens=flat_tokens,
                loss_masks=flat_masks,
                old_log_probs=flat_old_log_probs if has_old_log_probs[0] else None,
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
        restored.append(
            {
                "tokens": packed.tokens[start:end],
                "loss_mask": packed.loss_masks[start:end],
                "old_log_probs": old_log_probs,
                "reward": packed.rewards[slot],
                "source_index": source_index,
            }
        )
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
