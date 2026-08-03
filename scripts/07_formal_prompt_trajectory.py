"""Run the formal prompt -> answer trajectory contract without a GPU.

This lab shows the lesson 07 upstream boundary: a structured chat prompt (user
input) plus its generated answer (LLM answer) are encoded through the model chat
template, prompt/answer token ownership stays explicit, and the algorithm-side
signals (``old_log_probs`` / ``advantages`` / ``returns``) are *collected with
the sample at rollout time* -- the learner only re-aligns them to causal
targets.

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

from agentic_rl_infra_lab.prompt_trajectory import build_prompt_answer_trajectory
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

    # A rollout would sample this answer and record its per-token log-probs.  We
    # first build the token layout to know the length, then attach collected
    # placeholders in the token-aligned layout (index 0 is the placeholder).
    trajectory = build_prompt_answer_trajectory(
        _tokenizer(args.model_path),
        question="介绍你自己",
        answer="我是助手。",
        rollout_policy_version=7,
    )
    token_count = len(trajectory.tokens)
    collected_old_log_probs = [0.0] + [-0.1] * (token_count - 1)
    collected_advantages = [0.0] + [0.5] * (token_count - 1)
    collected_returns = [0.0] + [0.5] * (token_count - 1)

    trajectory = build_prompt_answer_trajectory(
        _tokenizer(args.model_path),
        question="介绍你自己",
        answer="我是助手。",
        rollout_policy_version=7,
        old_log_probs=collected_old_log_probs,
        advantages=collected_advantages,
        returns=collected_returns,
        reward=1.0,
    )
    learner_sample = trajectory.to_learner_sample()
    packed = pack_sequences([trajectory.as_packing_sample()], token_budget=token_count)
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
        f"total_tokens={token_count} trainable_tokens={trajectory.trainable_token_count} "
        f"learner_targets={len(learner_sample.targets)} (= total_tokens - 1) "
        f"reward={trajectory.reward} rollout_policy_version={trajectory.rollout_policy_version}"
    )

    # Token layout has length T; the learner shifts every collected field to the
    # T-1 causal-target layout by dropping the token-zero placeholder.
    assert len(trajectory.tokens) == len(trajectory.loss_mask) == token_count
    assert len(learner_sample.targets) == token_count - 1
    assert learner_sample.old_log_probs == tuple(collected_old_log_probs[1:])
    assert learner_sample.advantages == tuple(collected_advantages[1:])
    assert learner_sample.returns == tuple(collected_returns[1:])
    assert restored["tokens"] == list(trajectory.tokens)
    assert restored["loss_mask"] == list(trajectory.loss_mask)
    assert restored["old_log_probs"] == collected_old_log_probs
    assert restored["rollout_policy_version"] == 7
    assert restored["reward"] == 1.0
    print("PASSED: formal chat-template encoding, prompt/answer ownership, and collected-field alignment hold.")


if __name__ == "__main__":
    main()
