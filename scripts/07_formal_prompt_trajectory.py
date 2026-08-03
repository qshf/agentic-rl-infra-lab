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


def _online_old_log_probs(model_path: str, tokens: list[int]) -> list[float]:
    """Compute the rollout policy's per-token log-probs online.

    One forward pass over ``tokens`` yields ``log p(tokens[i] | tokens[:i])``.
    The result is token-aligned: index 0 is a placeholder (no preceding
    context) and index ``i`` is the log-prob of ``tokens[i]``.  This mirrors how
    a learner recomputes ``old_log_probs`` from the behavior policy instead of
    trusting values shipped by the rollout engine.
    """
    import torch
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)
    model.eval()
    input_ids = torch.tensor([tokens], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids).logits[0].float()  # [seq_len, vocab]
    log_probs = torch.log_softmax(logits, dim=-1)
    aligned = [0.0]
    for i in range(1, len(tokens)):
        aligned.append(log_probs[i - 1, tokens[i]].item())
    return aligned


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", help="optional local Hugging Face tokenizer/model directory")
    args = parser.parse_args()
    trajectory = build_calculator_trajectory(
        _tokenizer(args.model_path),
        question="What is 12 * 12 + 3?",
        expression="12 * 12 + 3",
    )
    # old_log_probs is computed online: one forward pass of the rollout policy
    # gives log p(token | prefix) per position.  With no --model-path the demo
    # tokenizer has no weights, so fall back to a placeholder here.
    # advantages/returns stay offline demo values -- they need the algorithm to
    # run a baseline/GAE across a group of samples, not a single trajectory.
    if args.model_path:
        token_aligned_old_log_probs = _online_old_log_probs(args.model_path, trajectory.tokens)
        old_log_probs_source = "online (model forward)"
    else:
        token_aligned_old_log_probs = [0.0] + [-0.1] * (len(trajectory.tokens) - 1)
        old_log_probs_source = "offline demo (no --model-path)"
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
    print(f"old_log_probs_source={old_log_probs_source} first_trainable={token_aligned_old_log_probs[1]:.4f}")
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
