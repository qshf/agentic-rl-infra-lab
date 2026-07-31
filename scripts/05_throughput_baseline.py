"""Measure a real single-GPU causal-LM learner baseline and emit one JSON record."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class BenchmarkConfig:
    """Inputs that define one throughput measurement."""

    model_path: str
    batch_size: int = 1
    seq_len: int = 512
    warmup_steps: int = 2
    steps: int = 8
    output: Path | None = None


def parse_args() -> BenchmarkConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", type=Path)
    parsed = parser.parse_args()
    return BenchmarkConfig(
        model_path=parsed.model_path,
        batch_size=parsed.batch_size,
        seq_len=parsed.seq_len,
        warmup_steps=parsed.warmup_steps,
        steps=parsed.steps,
        output=parsed.output,
    )


def _require_cuda() -> Any:
    """Import PyTorch only for a real benchmark and require a CUDA device."""

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("05_throughput_baseline requires a CUDA GPU")
    return torch


def _load_training_components(torch: Any, model_path: str) -> tuple[Any, int, Any]:
    """Load the model, switch it to train mode, and create its optimizer."""

    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True, dtype=torch.bfloat16
    ).to("cuda:0")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    return model, config.vocab_size, optimizer


def _build_synthetic_batch(
    torch: Any, config: BenchmarkConfig, vocab_size: int, device: Any
) -> tuple[Any, Any]:
    """Create fixed synthetic tokens and a response-only loss mask."""

    input_ids = torch.randint(
        vocab_size,
        (config.batch_size, config.seq_len),
        device=device,
    )
    target_mask = torch.zeros(config.batch_size, config.seq_len - 1, device=device)
    # The first half is prompt/environment context; only the second half is learner loss.
    target_mask[:, (config.seq_len - 1) // 2 :] = 1
    return input_ids, target_mask


def _masked_causal_lm_loss(functional: Any, logits: Any, input_ids: Any, target_mask: Any) -> Any:
    """Compute next-token NLL over the response portion of the synthetic batch."""

    next_token_logits = logits[:, :-1].float()
    targets = input_ids[:, 1:]
    nll = functional.cross_entropy(next_token_logits.transpose(1, 2), targets, reduction="none")
    return (nll * target_mask).sum() / target_mask.sum().clamp_min(1)


def _make_train_step(model: Any, optimizer: Any, input_ids: Any, target_mask: Any) -> Callable[[], None]:
    """Bind fixed benchmark state into the update operation measured each step."""

    import torch.nn.functional as functional

    def train_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        loss = _masked_causal_lm_loss(functional, model(input_ids).logits, input_ids, target_mask)
        loss.backward()
        optimizer.step()

    return train_step


def _warm_up(train_step: Callable[[], None], steps: int) -> None:
    for _ in range(steps):
        train_step()


def _measure_steps(torch: Any, device: Any, train_step: Callable[[], None], steps: int) -> tuple[float, int]:
    """Measure fixed-count updates after clearing the CUDA peak-memory statistic."""

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(steps):
        train_step()
    torch.cuda.synchronize()
    return time.perf_counter() - start, torch.cuda.max_memory_allocated(device)


def build_record(
    config: BenchmarkConfig,
    seconds: float,
    trainable_tokens: int,
    peak_memory_bytes: int,
) -> dict[str, str | int | float]:
    """Create the stable JSON schema consumed by benchmark result files."""

    total_tokens = config.steps * config.batch_size * config.seq_len
    return {
        "experiment": "single_gpu_train_only_baseline",
        "model_path": config.model_path,
        "batch_size": config.batch_size,
        "seq_len": config.seq_len,
        "steps": config.steps,
        "seconds": seconds,
        "model_tokens_per_second": total_tokens / seconds,
        "trainable_tokens_per_second": trainable_tokens / seconds,
        "peak_memory_gib": peak_memory_bytes / 2**30,
    }


def run_benchmark(config: BenchmarkConfig) -> dict[str, str | int | float]:
    """Run warmup and measured learner updates, returning their summary record."""

    torch = _require_cuda()
    device = torch.device("cuda:0")
    model, vocab_size, optimizer = _load_training_components(torch, config.model_path)
    input_ids, target_mask = _build_synthetic_batch(torch, config, vocab_size, device)
    train_step = _make_train_step(model, optimizer, input_ids, target_mask)
    _warm_up(train_step, config.warmup_steps)
    seconds, peak_memory_bytes = _measure_steps(torch, device, train_step, config.steps)
    trainable_tokens = int(config.steps * target_mask.sum().item())
    return build_record(config, seconds, trainable_tokens, peak_memory_bytes)


def write_record(record: dict[str, str | int | float], output: Path | None) -> None:
    """Print a readable record and append its compact representation to JSONL when requested."""

    print(json.dumps(record, ensure_ascii=False, indent=2))
    if output is None:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    config = parse_args()
    write_record(run_benchmark(config), config.output)


if __name__ == "__main__":
    main()
