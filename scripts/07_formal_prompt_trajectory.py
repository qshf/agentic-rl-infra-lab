"""Run the formal prompt -> answer trajectory contract, optionally with SGLang.

This lab shows the lesson 07 upstream boundary: a structured chat prompt (user
input) plus its generated answer (LLM answer) are encoded through the model chat
template, prompt/answer token ownership stays explicit, and the algorithm-side
signal ``old_log_probs`` is *collected at rollout time by the behavior policy* --
the learner only re-aligns it to causal targets, it never recomputes it.

With ``--model-path`` the real rollout runs against an SGLang server (native
``/generate`` with ``return_logprob=True``, mirroring
``slime-agentic-zero-repro``'s ``toolorchestra/rollout.py``).  SGLang samples the
answer and returns each generated token's log-prob in
``meta_info["output_token_logprobs"]``; those are the genuine ``old_log_probs``.
``advantages`` / ``returns`` stay placeholders -- a single trajectory cannot
produce them; they need the algorithm (GRPO/PPO) to run a baseline/GAE across a
group of samples.

Without ``--model-path`` a deterministic tokenizer and a fixed answer keep the
contract runnable in the CPU-only development environment (placeholder log-probs).

Launch SGLang first (separate container, see docs/ops/sync-5090.md)::

    docker run -d --name sglang-qwen3 --gpus device=0 --network host \\
      -v /home/ubuntu/models/Qwen/Qwen3-0.6B:/models/Qwen3-0.6B:ro \\
      lmsysorg/sglang:latest python -m sglang.launch_server \\
      --model-path /models/Qwen3-0.6B --served-model-name Qwen/Qwen3-0.6B \\
      --port 30000 --host 0.0.0.0 --trust-remote-code \\
      --mem-fraction-static 0.62 --context-length 4096 --disable-cuda-graph

The SGLang container uses ``--network host`` (host localhost:30000).  From the
bridge-networked lab container, reach it via the docker gateway, e.g.
``--sglang-url http://172.17.0.1:30000/generate``.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentic_rl_infra_lab.prompt_trajectory import (
    build_prompt_answer_trajectory,
    encode_chat_prompt,
)
from agentic_rl_infra_lab.packing import pack_sequences, unpack_sequences

QUESTION = "介绍你自己"
SYSTEM_PROMPT = "You are a helpful assistant."
ROLLOUT_POLICY_VERSION = 7
DEFAULT_SGLANG_URL = "http://localhost:30000/generate"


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


def _sglang_rollout(sglang_url, prompt_text, *, max_new_tokens=256, temperature=1.0):
    """Collect one rollout from an SGLang server via the native /generate endpoint.

    Mirrors slime-agentic-zero-repro's toolorchestra/rollout.py: POST the
    chat-template-formatted prompt with ``return_logprob=True`` and read the
    per-token sampling log-probs from ``meta_info["output_token_logprobs"]``
    (only the generated tokens, each a ``(log_prob, token_id, ...)`` tuple).
    """

    payload = {
        "text": prompt_text,
        "sampling_params": {"max_new_tokens": max_new_tokens, "temperature": temperature},
        "return_logprob": True,
    }
    request = urllib.request.Request(
        sglang_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=360) as response:
        result = json.loads(response.read().decode("utf-8"))

    pairs = result["meta_info"]["output_token_logprobs"]
    answer_log_probs = [float(pair[0]) for pair in pairs]
    answer_ids = [int(pair[1]) for pair in pairs]
    answer_text = result["text"] or "<empty>"
    return answer_text, answer_ids, answer_log_probs


def _collect_trajectory(model_path, sglang_url):
    """Produce a trajectory whose old_log_probs are collected at rollout time."""

    tokenizer = _tokenizer(model_path)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": QUESTION},
    ]
    prompt_text, prompt_ids = encode_chat_prompt(tokenizer, messages)
    prompt_len = len(prompt_ids)

    if model_path:
        answer_text, answer_ids, answer_log_probs = _sglang_rollout(sglang_url, prompt_text)
        source = f"SGLang rollout @ {sglang_url} (return_logprob)"
    else:
        # CPU fallback: fixed answer, placeholder sampling log-probs.
        answer_text = "我是助手。"
        answer_ids = [int(v) for v in tokenizer.encode(answer_text, add_special_tokens=False)]
        answer_log_probs = [-0.1] * len(answer_ids)
        source = "offline placeholder (no --model-path)"

    # Token-aligned collected fields (length T, index 0 is the placeholder).
    # Prompt tokens were not sampled by the policy, so their old_log_probs are 0;
    # answer tokens carry the log-probs SGLang recorded while generating them.
    old_log_probs = [0.0] * prompt_len + answer_log_probs
    advantages = [0.0] * prompt_len + [0.5] * len(answer_ids)
    returns = [0.0] * prompt_len + [0.5] * len(answer_ids)

    trajectory = build_prompt_answer_trajectory(
        tokenizer,
        question=QUESTION,
        answer=answer_text,
        rollout_policy_version=ROLLOUT_POLICY_VERSION,
        old_log_probs=old_log_probs,
        advantages=advantages,
        returns=returns,
        reward=1.0,
        answer_token_ids=answer_ids,
        system_prompt=SYSTEM_PROMPT,
    )
    return trajectory, old_log_probs, advantages, returns, source


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", help="local HF tokenizer dir; enables the SGLang rollout")
    parser.add_argument("--sglang-url", default=DEFAULT_SGLANG_URL, help="SGLang /generate endpoint")
    args = parser.parse_args()

    trajectory, old_log_probs, advantages, returns, source = _collect_trajectory(args.model_path, args.sglang_url)
    token_count = len(trajectory.tokens)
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
    first_answer_index = trajectory.segments[1].start
    print(
        f"total_tokens={token_count} trainable_tokens={trajectory.trainable_token_count} "
        f"learner_targets={len(learner_sample.targets)} (= total_tokens - 1) "
        f"reward={trajectory.reward} rollout_policy_version={trajectory.rollout_policy_version}"
    )
    print(
        f"old_log_probs_source={source} "
        f"first_answer_log_prob={old_log_probs[first_answer_index]:.4f}"
    )

    # Token layout has length T; the learner shifts every collected field to the
    # T-1 causal-target layout by dropping the token-zero placeholder.
    assert len(trajectory.tokens) == len(trajectory.loss_mask) == token_count
    assert len(learner_sample.targets) == token_count - 1
    assert learner_sample.old_log_probs == tuple(old_log_probs[1:])
    assert learner_sample.advantages == tuple(advantages[1:])
    assert learner_sample.returns == tuple(returns[1:])
    assert restored["tokens"] == list(trajectory.tokens)
    assert restored["loss_mask"] == list(trajectory.loss_mask)
    assert restored["old_log_probs"] == old_log_probs
    assert restored["rollout_policy_version"] == ROLLOUT_POLICY_VERSION
    assert restored["reward"] == 1.0
    print("PASSED: formal chat-template encoding, prompt/answer ownership, and collected-field alignment hold.")


if __name__ == "__main__":
    main()
