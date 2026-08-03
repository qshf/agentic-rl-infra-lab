"""Formal prompt encoding and a user/answer trajectory contract.

The infrastructure experiments previously started from hand-written token ids.
This module adds the smallest realistic upstream boundary: a structured chat
prompt (user input) plus its generated answer (LLM answer) are rendered by the
model tokenizer, while the prompt/answer segments stay explicit so their learner
masks remain auditable.

Algorithm-side signals (``old_log_probs`` / ``advantages`` / ``returns`` /
``reward``) are *collected with the sample at rollout time* and carried through
verbatim.  The learner infrastructure only re-aligns them to causal targets; it
never recomputes them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence


class ChatTokenizer(Protocol):
    """The subset of a Hugging Face tokenizer needed by this experiment."""

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str: ...

    def encode(self, text: str, *, add_special_tokens: bool = True) -> Sequence[int]: ...


@dataclass(frozen=True)
class EncodedSegment:
    kind: str
    text: str
    start: int
    end: int
    loss_mask: int


@dataclass(frozen=True)
class EncodedTrajectory:
    """A token-aligned user/answer trajectory ready for packing or learner input.

    ``old_log_probs`` / ``advantages`` / ``returns`` use the token-aligned
    teaching layout: length ``len(tokens)`` with index 0 as a placeholder.  They
    are supplied by the rollout/algorithm side at collection time, not derived
    here.
    """

    messages: tuple[dict[str, str], ...]
    prompt_text: str
    tokens: tuple[int, ...]
    loss_mask: tuple[int, ...]
    segments: tuple[EncodedSegment, ...]
    rollout_policy_version: int
    reward: float = 0.0
    old_log_probs: tuple[float, ...] | None = None
    advantages: tuple[float, ...] | None = None
    returns: tuple[float, ...] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def trainable_token_count(self) -> int:
        return sum(self.loss_mask)

    def as_packing_sample(self) -> dict[str, Any]:
        """Return the dict shape consumed by ``packing.pack_sequences``."""

        sample: dict[str, Any] = {
            "tokens": list(self.tokens),
            "loss_mask": list(self.loss_mask),
            "reward": self.reward,
            "rollout_policy_version": self.rollout_policy_version,
            "metadata": self.metadata,
        }
        for name, values in (
            ("old_log_probs", self.old_log_probs),
            ("advantages", self.advantages),
            ("returns", self.returns),
        ):
            if values is not None:
                sample[name] = list(values)
        return sample

    def to_learner_sample(self):
        """Adapt this collected trajectory into the lesson 07 learner ABI.

        Reads the algorithm-side fields already carried on the trajectory and
        shifts every token-aligned array into causal-target coordinates.
        """

        from .learner_contract import LearnerSample

        return LearnerSample.from_token_aligned(
            tokens=self.tokens,
            loss_mask=self.loss_mask,
            rollout_policy_version=self.rollout_policy_version,
            old_log_probs=self.old_log_probs,
            advantages=self.advantages,
            returns=self.returns,
        )


def _tokenize(tokenizer: ChatTokenizer, text: str) -> list[int]:
    values = tokenizer.encode(text, add_special_tokens=False)
    return [int(value) for value in values]


def encode_chat_prompt(
    tokenizer: ChatTokenizer,
    messages: list[dict[str, str]],
) -> tuple[str, list[int]]:
    """Apply the tokenizer's chat template and return its prompt token ids.

    ``enable_thinking`` is supported by Qwen3 tokenizers but not by every
    tokenizer.  The fallback keeps the adapter portable without falling back to
    hand-rendered role markers.
    """

    kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": False,
    }
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("chat template must return a non-empty rendered prompt")
    return rendered, _tokenize(tokenizer, rendered)


def _append_segment(
    tokens: list[int],
    segments: list[EncodedSegment],
    tokenizer: ChatTokenizer,
    kind: str,
    text: str,
    loss_mask: int,
    token_ids: Sequence[int] | None = None,
) -> None:
    if loss_mask not in (0, 1):
        raise ValueError("loss_mask must be 0 or 1")
    # A rollout that already produced token ids (and their sampling log-probs)
    # passes them in so the segment stays aligned with those collected values;
    # otherwise the text is encoded here.
    encoded = [int(value) for value in token_ids] if token_ids is not None else _tokenize(tokenizer, text)
    if not encoded:
        raise ValueError(f"{kind} segment encoded to zero tokens")
    start = len(tokens)
    tokens.extend(encoded)
    segments.append(EncodedSegment(kind, text, start, len(tokens), loss_mask))


def _validate_collected(name: str, values: Sequence[float] | None, token_count: int) -> tuple[float, ...] | None:
    """Check a collected token-aligned field before storing it on the trajectory."""

    if values is None:
        return None
    if len(values) != token_count:
        raise ValueError(f"{name} must be token-aligned: {len(values)} != {token_count}")
    if values[0] != 0.0:
        raise ValueError(f"{name}[0] must be the zero placeholder for token zero")
    return tuple(float(value) for value in values)


def build_prompt_answer_trajectory(
    tokenizer: ChatTokenizer,
    *,
    question: str,
    answer: str,
    rollout_policy_version: int,
    old_log_probs: Sequence[float] | None = None,
    advantages: Sequence[float] | None = None,
    returns: Sequence[float] | None = None,
    reward: float = 0.0,
    answer_token_ids: Sequence[int] | None = None,
    system_prompt: str = "You are a helpful assistant.",
) -> EncodedTrajectory:
    """Build one structured user-prompt + LLM-answer trajectory.

    The prompt (system + user turn) is encoded through ``apply_chat_template``;
    the generated answer is appended as a separate segment.  The answer trains
    (mask 1) while the prompt does not (mask 0).  Algorithm-side signals are
    passed in as already-collected token-aligned arrays and stored verbatim.

    ``answer_token_ids`` lets a rollout pass the exact tokens it sampled (so the
    collected ``old_log_probs`` stay aligned); otherwise ``answer`` is encoded.
    """

    if not question.strip():
        raise ValueError("question must be non-empty")
    if not answer.strip():
        raise ValueError("answer must be non-empty")

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    prompt_text, prompt_tokens = encode_chat_prompt(tokenizer, messages)
    tokens = list(prompt_tokens)
    segments = [EncodedSegment("prompt", prompt_text, 0, len(tokens), 0)]
    _append_segment(tokens, segments, tokenizer, "answer", answer, 1, token_ids=answer_token_ids)

    loss_mask = [segments[0].loss_mask] * len(prompt_tokens)
    for segment in segments[1:]:
        loss_mask.extend([segment.loss_mask] * (segment.end - segment.start))

    token_count = len(tokens)
    return EncodedTrajectory(
        messages=tuple(messages),
        prompt_text=prompt_text,
        tokens=tuple(tokens),
        loss_mask=tuple(loss_mask),
        segments=tuple(segments),
        rollout_policy_version=rollout_policy_version,
        reward=reward,
        old_log_probs=_validate_collected("old_log_probs", old_log_probs, token_count),
        advantages=_validate_collected("advantages", advantages, token_count),
        returns=_validate_collected("returns", returns, token_count),
        metadata={"question": question, "answer": answer},
    )
