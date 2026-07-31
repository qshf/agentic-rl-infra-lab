"""Explicit timing and token denominators for learner-side performance traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass


def _rate(numerator: int, seconds: float) -> float:
    return numerator / seconds if seconds > 0 else 0.0


@dataclass(frozen=True)
class LearnerTrace:
    """One learner update, split into phases that have different remedies."""

    rollout_id: int
    rollout_policy_version: int
    trainer_policy_version: int
    samples: int
    model_tokens: int
    trainable_tokens: int
    batch_preparation_seconds: float
    log_prob_seconds: float
    forward_backward_seconds: float
    optimizer_seconds: float
    weight_publish_seconds: float

    def __post_init__(self) -> None:
        if min(self.rollout_id, self.rollout_policy_version, self.trainer_policy_version) < 0:
            raise ValueError("rollout and policy versions must be non-negative")
        if min(self.samples, self.model_tokens, self.trainable_tokens) < 0:
            raise ValueError("sample and token counts must be non-negative")
        if self.trainable_tokens > self.model_tokens:
            raise ValueError("trainable_tokens cannot exceed model_tokens")
        phase_values = (
            self.batch_preparation_seconds,
            self.log_prob_seconds,
            self.forward_backward_seconds,
            self.optimizer_seconds,
            self.weight_publish_seconds,
        )
        if any(seconds < 0 for seconds in phase_values):
            raise ValueError("phase durations must be non-negative")

    @property
    def learner_update_seconds(self) -> float:
        """Time to consume algorithm output and finish the learner optimizer update."""

        return (
            self.batch_preparation_seconds
            + self.log_prob_seconds
            + self.forward_backward_seconds
            + self.optimizer_seconds
        )

    @property
    def learner_end_to_end_seconds(self) -> float:
        """Synchronous learner path including publication of the resulting version."""

        return self.learner_update_seconds + self.weight_publish_seconds

    def to_dict(self) -> dict[str, int | float]:
        data = asdict(self)
        data.update(
            {
                "learner_update_seconds": self.learner_update_seconds,
                "learner_end_to_end_seconds": self.learner_end_to_end_seconds,
                "model_tokens_per_update_second": _rate(self.model_tokens, self.learner_update_seconds),
                "trainable_tokens_per_compute_second": _rate(
                    self.trainable_tokens, self.forward_backward_seconds + self.optimizer_seconds
                ),
                "policy_version_gap": self.trainer_policy_version - self.rollout_policy_version,
            }
        )
        return data


def summarize_learner_traces(traces: list[LearnerTrace]) -> dict[str, int | float]:
    """Aggregate repeated updates without averaging per-update rates."""

    if not traces:
        return {"updates": 0, "samples": 0, "model_tokens": 0, "trainable_tokens": 0}
    samples = sum(trace.samples for trace in traces)
    model_tokens = sum(trace.model_tokens for trace in traces)
    trainable_tokens = sum(trace.trainable_tokens for trace in traces)
    update_seconds = sum(trace.learner_update_seconds for trace in traces)
    end_to_end_seconds = sum(trace.learner_end_to_end_seconds for trace in traces)
    compute_seconds = sum(trace.forward_backward_seconds + trace.optimizer_seconds for trace in traces)
    return {
        "updates": len(traces),
        "samples": samples,
        "model_tokens": model_tokens,
        "trainable_tokens": trainable_tokens,
        "learner_update_seconds": update_seconds,
        "learner_end_to_end_seconds": end_to_end_seconds,
        "model_tokens_per_update_second": _rate(model_tokens, update_seconds),
        "trainable_tokens_per_compute_second": _rate(trainable_tokens, compute_seconds),
    }
