"""V9 metric definitions shared by isolated and end-to-end experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


def _rate(numerator: int, seconds: float) -> float:
    return numerator / seconds if seconds > 0 else 0.0


@dataclass(frozen=True)
class IterationMetrics:
    """One Agentic-RL iteration with explicit token and time denominators."""

    rollout_id: int
    rollout_policy_version: int
    trainer_policy_version: int
    prompt_tokens: int
    completion_tokens: int
    trainable_tokens: int
    generation_seconds: float
    tool_wait_seconds: float
    train_forward_backward_seconds: float
    optimizer_seconds: float
    weight_sync_seconds: float
    peak_memory_bytes: int = 0
    packed_tokens: int = 0
    token_budget: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        learner_seconds = self.train_forward_backward_seconds + self.optimizer_seconds
        end_to_end_seconds = (
            self.generation_seconds
            + self.tool_wait_seconds
            + learner_seconds
            + self.weight_sync_seconds
        )
        data.update(
            {
                "learner_seconds": learner_seconds,
                "end_to_end_seconds": end_to_end_seconds,
                "generation_tokens_per_second": _rate(self.completion_tokens, self.generation_seconds),
                "trainable_tokens_per_second": _rate(self.trainable_tokens, learner_seconds),
                "policy_version_gap": self.trainer_policy_version - self.rollout_policy_version,
                "packing_fill_ratio": (
                    self.packed_tokens / self.token_budget if self.token_budget > 0 else 0.0
                ),
            }
        )
        return data
