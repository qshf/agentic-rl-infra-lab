"""Framework-free learner input contract for causal language-model training.

Algorithm code decides rewards and advantages. This module only makes their
coordinate system explicit before a learner packs or shards the data.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


TargetValues = tuple[float, ...]


def token_layout_to_target_layout(values: Sequence[int | float]) -> tuple[int | float, ...]:
    """Drop token zero, which a causal LM never predicts from a preceding token."""

    if len(values) < 2:
        raise ValueError("a causal-LM sequence needs at least two token-aligned values")
    return tuple(values[1:])


def _validate_target_values(name: str, values: TargetValues | None, target_length: int) -> None:
    if values is not None and len(values) != target_length:
        raise ValueError(f"{name} must align with causal targets: {len(values)} != {target_length}")


@dataclass(frozen=True)
class LearnerSample:
    """One algorithm-produced sample in the learner's causal target coordinates.

    ``target_mask[i]`` and every optional target-aligned field describe the
    prediction of ``tokens[i + 1]`` from the logit at position ``i``.
    """

    tokens: tuple[int, ...]
    target_mask: tuple[int, ...]
    rollout_policy_version: int
    old_log_probs: TargetValues | None = None
    advantages: TargetValues | None = None
    returns: TargetValues | None = None

    def __post_init__(self) -> None:
        if len(self.tokens) < 2:
            raise ValueError("a learner sample needs at least two tokens")
        target_length = len(self.tokens) - 1
        if len(self.target_mask) != target_length:
            raise ValueError("target_mask must have len(tokens) - 1 entries")
        if any(value not in (0, 1) for value in self.target_mask):
            raise ValueError("target_mask must contain only 0 or 1")
        if self.rollout_policy_version < 0:
            raise ValueError("rollout_policy_version must be non-negative")
        _validate_target_values("old_log_probs", self.old_log_probs, target_length)
        _validate_target_values("advantages", self.advantages, target_length)
        _validate_target_values("returns", self.returns, target_length)

    @classmethod
    def from_token_aligned(
        cls,
        *,
        tokens: Sequence[int],
        loss_mask: Sequence[int],
        rollout_policy_version: int,
        old_log_probs: Sequence[float] | None = None,
        advantages: Sequence[float] | None = None,
        returns: Sequence[float] | None = None,
    ) -> LearnerSample:
        """Adapt the token-aligned teaching layout used by the existing packing lab."""

        if len(loss_mask) != len(tokens):
            raise ValueError("loss_mask must align with tokens before causal shifting")
        if len(tokens) < 2:
            raise ValueError("a causal-LM sequence needs at least two tokens")
        if loss_mask[0] != 0:
            raise ValueError("loss_mask[0] must be 0: token zero has no causal target")
        for name, values in (
            ("old_log_probs", old_log_probs),
            ("advantages", advantages),
            ("returns", returns),
        ):
            if values is not None and len(values) != len(tokens):
                raise ValueError(f"{name} must align with tokens before causal shifting")
        if old_log_probs is not None and old_log_probs[0] != 0.0:
            raise ValueError("old_log_probs[0] must be the zero placeholder for token zero")
        return cls(
            tokens=tuple(tokens),
            target_mask=tuple(token_layout_to_target_layout(loss_mask)),
            rollout_policy_version=rollout_policy_version,
            old_log_probs=(
                tuple(token_layout_to_target_layout(old_log_probs)) if old_log_probs is not None else None
            ),
            advantages=(tuple(token_layout_to_target_layout(advantages)) if advantages is not None else None),
            returns=tuple(token_layout_to_target_layout(returns)) if returns is not None else None,
        )

    @property
    def targets(self) -> tuple[int, ...]:
        """Tokens predicted by the corresponding causal-LM logits."""

        return self.tokens[1:]

    @property
    def trainable_target_indices(self) -> tuple[int, ...]:
        """Indices into ``targets`` and target-aligned tensors where loss is active."""

        return tuple(index for index, value in enumerate(self.target_mask) if value)

    @property
    def trainable_tokens(self) -> int:
        return sum(self.target_mask)


def require_single_rollout_policy_version(samples: Sequence[LearnerSample]) -> int:
    """Return the shared behavior-policy version or reject a mixed-version learner batch."""

    if not samples:
        raise ValueError("a learner batch cannot be empty")
    versions = {sample.rollout_policy_version for sample in samples}
    if len(versions) != 1:
        raise ValueError(f"learner batch mixes rollout policy versions: {sorted(versions)}")
    return versions.pop()


def masked_mean(values: Sequence[float], target_mask: Sequence[int]) -> float:
    """Average target-aligned values only where the learner will apply loss."""

    if len(values) != len(target_mask):
        raise ValueError("values and target_mask must align")
    active_values = [value for value, mask in zip(values, target_mask, strict=True) if mask]
    return sum(active_values) / len(active_values) if active_values else 0.0
