"""Run the V10 causal learner-input contract experiment without a GPU."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.learner_contract import (
    LearnerSample,
    masked_mean,
    require_single_rollout_policy_version,
)


def main() -> None:
    # This representation is token-aligned at the rollout boundary. Position zero
    # is context only: logits[0] predicts tokens[1], not tokens[0].
    sample = LearnerSample.from_token_aligned(
        tokens=[101, 11, 12, 201, 202, 13],
        loss_mask=[0, 1, 1, 0, 0, 1],
        old_log_probs=[0.0, -1.2, -0.7, -0.1, -0.2, -0.8],
        advantages=[0.0, 0.4, 0.4, 0.0, 0.0, 0.4],
        rollout_policy_version=7,
    )

    # The learner sees aligned targets, scores, and masks, all of length T - 1.
    assert sample.targets == (11, 12, 201, 202, 13)
    assert sample.target_mask == (1, 1, 0, 0, 1)
    assert sample.old_log_probs == (-1.2, -0.7, -0.1, -0.2, -0.8)
    assert sample.trainable_target_indices == (0, 1, 4)
    assert sample.trainable_tokens == 3
    assert masked_mean(sample.old_log_probs, sample.target_mask) == (-1.2 - 0.7 - 0.8) / 3
    assert require_single_rollout_policy_version([sample]) == 7

    print(f"targets={sample.targets}")
    print(f"target_mask={sample.target_mask} trainable_indices={sample.trainable_target_indices}")
    print(f"rollout_policy_version={sample.rollout_policy_version}")
    print("PASSED: causal target alignment and learner batch version contract hold.")


if __name__ == "__main__":
    main()
