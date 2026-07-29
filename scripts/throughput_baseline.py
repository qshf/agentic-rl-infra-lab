"""Measure a real single-GPU causal-LM learner baseline and emit one JSON record."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    import torch
    import torch.nn.functional as functional
    from transformers import AutoConfig, AutoModelForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError("throughput_baseline requires a CUDA GPU")
    device = torch.device("cuda:0")
    config = AutoConfig.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, dtype=torch.bfloat16
    ).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    vocab_size = config.vocab_size
    input_ids = torch.randint(vocab_size, (args.batch_size, args.seq_len), device=device)
    # The first half is prompt/environment context; only the second half is learner loss.
    target_mask = torch.zeros(args.batch_size, args.seq_len - 1, device=device)
    target_mask[:, (args.seq_len - 1) // 2 :] = 1

    def train_step() -> None:
        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids).logits[:, :-1].float()
        targets = input_ids[:, 1:]
        nll = functional.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        loss = (nll * target_mask).sum() / target_mask.sum().clamp_min(1)
        loss.backward()
        optimizer.step()

    for _ in range(args.warmup_steps):
        train_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(args.steps):
        train_step()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    total_tokens = args.steps * args.batch_size * args.seq_len
    trainable_tokens = int(args.steps * target_mask.sum().item())
    record = {
        "experiment": "single_gpu_train_only_baseline",
        "model_path": args.model_path,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "steps": args.steps,
        "seconds": seconds,
        "model_tokens_per_second": total_tokens / seconds,
        "trainable_tokens_per_second": trainable_tokens / seconds,
        "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30,
    }
    print(json.dumps(record, ensure_ascii=False, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
