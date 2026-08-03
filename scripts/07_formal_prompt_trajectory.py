"""Run the formal prompt -> calculator trajectory contract without a GPU.

Use ``--model-path`` with a local Hugging Face tokenizer to inspect real model
tokens.  Without it, the deterministic tokenizer keeps the contract runnable in
the CPU-only development environment.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.prompt_trajectory import build_calculator_trajectory
from agentic_rl_infra_lab.packing import pack_sequences, unpack_sequences


class DemoTokenizer:
    """Small tokenizer substitute used only to make this lab dependency-free."""

    def apply_chat_template(self, messages, **kwargs):
        if not kwargs.get("add_generation_prompt"):
            raise ValueError("the trajectory contract requires a generation prompt")
        return json.dumps(messages, ensure_ascii=False, separators=(",", ":")) + "<assistant>"

    def encode(self, text, *, add_special_tokens=True):
        return [1000 + byte for byte in text.encode("utf-8")]


def _tokenizer(model_path: str | None):
    if not model_path:
        return DemoTokenizer()
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", help="optional local Hugging Face tokenizer/model directory")
    args = parser.parse_args()
    trajectory = build_calculator_trajectory(
        _tokenizer(args.model_path),
        question="What is 12 * 12 + 3?",
        expression="12 * 12 + 3",
    )
    # Offline demo values exercise the ABI shape; real old_log_probs/advantages/
    # returns must come from the rollout/algorithm side.
    token_aligned_old_log_probs = [0.0] + [-0.1] * (len(trajectory.tokens) - 1)
    token_aligned_advantages = [0.0] + [trajectory.reward] * (len(trajectory.tokens) - 1)
    token_aligned_returns = [0.0] + [trajectory.reward] * (len(trajectory.tokens) - 1)
    learner_sample = trajectory.to_learner_sample(
        rollout_policy_version=7,
        old_log_probs=token_aligned_old_log_probs,
        advantages=token_aligned_advantages,
        returns=token_aligned_returns,
    )
    packed = pack_sequences(
        [
            {
                **trajectory.as_packing_sample(),
                "old_log_probs": token_aligned_old_log_probs,
                "advantages": token_aligned_advantages,
                "returns": token_aligned_returns,
                "rollout_policy_version": learner_sample.rollout_policy_version,
            }
        ],
        token_budget=len(trajectory.tokens),
    )
    restored = unpack_sequences(packed[0])[0]
    print(
        f"prompt_chars={len(trajectory.prompt_text)} "
        f"prompt_tokens={trajectory.segments[0].end - trajectory.segments[0].start}"
    )
    for segment in trajectory.segments:
        print(
            f"{segment.kind}: tokens={segment.end - segment.start} "
            f"mask={segment.loss_mask} text={segment.text[:100]!r}"
        )
    print(
        f"total_tokens={len(trajectory.tokens)} trainable_tokens={trajectory.trainable_token_count} "
        f"target_tokens={len(learner_sample.targets)} reward={trajectory.reward} "
        f"tool_result={trajectory.metadata['tool_result']}"
    )
    assert len(trajectory.tokens) == len(trajectory.loss_mask)
    assert len(learner_sample.targets) == len(trajectory.tokens) - 1
    assert learner_sample.old_log_probs == tuple(token_aligned_old_log_probs[1:])
    assert learner_sample.advantages == tuple(token_aligned_advantages[1:])
    assert restored["advantages"] == token_aligned_advantages
    assert restored["returns"] == token_aligned_returns
    assert restored["rollout_policy_version"] == 7
    assert trajectory.reward == 1.0
    print("PASSED: formal chat-template encoding, safe computation, and token ownership hold.")


if __name__ == "__main__":
    main()
