"""Formal prompt encoding and calculator trajectory contracts.

The infrastructure experiments previously started from hand-written token ids.
This module adds the smallest realistic upstream boundary: structured chat
messages are rendered by the model tokenizer, while assistant/tool segments are
kept explicit so their learner masks remain auditable.
"""

from __future__ import annotations

import ast
import json
import operator
from dataclasses import dataclass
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
    """A token-aligned calculator trajectory ready for packing or learner input."""

    messages: tuple[dict[str, str], ...]
    prompt_text: str
    tokens: tuple[int, ...]
    loss_mask: tuple[int, ...]
    segments: tuple[EncodedSegment, ...]
    reward: float
    metadata: dict[str, Any]

    @property
    def trainable_token_count(self) -> int:
        return sum(self.loss_mask)

    def as_packing_sample(self) -> dict[str, Any]:
        """Return the dict shape consumed by ``packing.pack_sequences``."""

        return {
            "tokens": list(self.tokens),
            "loss_mask": list(self.loss_mask),
            "reward": self.reward,
            "metadata": self.metadata,
        }

    def to_learner_sample(
        self,
        *,
        rollout_policy_version: int,
        old_log_probs: Sequence[float] | None = None,
        advantages: Sequence[float] | None = None,
        returns: Sequence[float] | None = None,
    ):
        """Adapt this algorithm-side trajectory into the lesson 07 learner ABI."""

        from .learner_contract import LearnerSample

        return LearnerSample.from_token_aligned(
            tokens=self.tokens,
            loss_mask=self.loss_mask,
            rollout_policy_version=rollout_policy_version,
            old_log_probs=old_log_probs,
            advantages=advantages,
            returns=returns,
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
    tokens: list[int], segments: list[EncodedSegment], tokenizer: ChatTokenizer, kind: str, text: str, loss_mask: int
) -> None:
    if loss_mask not in (0, 1):
        raise ValueError("loss_mask must be 0 or 1")
    encoded = _tokenize(tokenizer, text)
    if not encoded:
        raise ValueError(f"{kind} segment encoded to zero tokens")
    start = len(tokens)
    tokens.extend(encoded)
    segments.append(EncodedSegment(kind, text, start, len(tokens), loss_mask))


def _evaluate(node: ast.AST) -> int | float:
    binary_ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
    }
    unary_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in binary_ops:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 12:
            raise ValueError("exponent is too large")
        return binary_ops[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in unary_ops:
        return unary_ops[type(node.op)](_evaluate(node.operand))
    raise ValueError("expression contains an unsupported calculator operation")


def calculate_expression(expression: str) -> str:
    """Evaluate a small arithmetic expression without executing arbitrary code."""

    if not expression.strip() or len(expression) > 256:
        raise ValueError("calculator expression must be non-empty and at most 256 characters")
    try:
        value = _evaluate(ast.parse(expression, mode="eval").body)
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"invalid calculator expression: {expression!r}") from exc
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return format(value, ".12g") if isinstance(value, float) else str(value)


def build_calculator_trajectory(
    tokenizer: ChatTokenizer,
    *,
    question: str,
    expression: str,
    final_answer: str | None = None,
    system_prompt: str = "You are a math assistant. Use the calculator tool before giving an answer.",
) -> EncodedTrajectory:
    """Build one structured calculator rollout with explicit token ownership.

    The initial context is encoded through ``apply_chat_template``.  Generated
    assistant text and the tool observation are then appended as separate
    segments; assistant segments train (mask 1), while prompt/tool segments do
    not (mask 0).
    """

    if not question.strip():
        raise ValueError("question must be non-empty")
    tool_result = calculate_expression(expression)
    answer = tool_result if final_answer is None else final_answer.strip()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    prompt_text, prompt_tokens = encode_chat_prompt(tokenizer, messages)
    tokens = list(prompt_tokens)
    segments = [EncodedSegment("prompt", prompt_text, 0, len(tokens), 0)]
    tool_call = "<tool_call>" + json.dumps(
        {"name": "calculator", "arguments": {"expression": expression}},
        ensure_ascii=False,
        separators=(",", ":"),
    ) + "</tool_call>"
    tool_observation = json.dumps(
        {"tool": "calculator", "status": "ok", "output": tool_result},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    final_text = f"The answer is {answer}."
    _append_segment(tokens, segments, tokenizer, "assistant_tool_call", tool_call, 1)
    _append_segment(tokens, segments, tokenizer, "tool_return", tool_observation, 0)
    _append_segment(tokens, segments, tokenizer, "assistant_final", final_text, 1)
    loss_mask = [segments[0].loss_mask] * len(prompt_tokens)
    for segment in segments[1:]:
        loss_mask.extend([segment.loss_mask] * (segment.end - segment.start))
    reward = 1.0 if answer == tool_result else 0.0
    return EncodedTrajectory(
        messages=tuple(messages),
        prompt_text=prompt_text,
        tokens=tuple(tokens),
        loss_mask=tuple(loss_mask),
        segments=tuple(segments),
        reward=reward,
        metadata={
            "expression": expression,
            "tool_result": tool_result,
            "final_answer": answer,
            "tool_event": {"name": "calculator", "status": "ok", "output": tool_result},
        },
    )
