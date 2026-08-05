"""第 11 课 GPU 实验：给真实 FSDP2 训练步打相位计时 → LearnerTrace。

用两卡 torchrun 启动。复用 ``02_fsdp_one_step`` 的真实模型与 response-only 更新，把一次 learner
更新拆成五个有不同优化手段的相位分别计时：batch 准备、old log-prob 重算、forward/backward、
optimizer、权重发布（全参数 all-gather）。多步聚合用 ``summarize_learner_traces``——总 token /
总秒，而不是对每步的 rate 取平均。

它把 V14 的 ``LearnerTrace`` 契约接到真实 FSDP 执行上，证明相位计时与 token 分母在 GPU 路径
上同样成立。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_FSDP_SPEC = importlib.util.spec_from_file_location(
    "fsdp_one_step", Path(__file__).with_name("02_fsdp_one_step.py")
)
assert _FSDP_SPEC is not None and _FSDP_SPEC.loader is not None
fsdp = importlib.util.module_from_spec(_FSDP_SPEC)
sys.modules[_FSDP_SPEC.name] = fsdp
_FSDP_SPEC.loader.exec_module(fsdp)
from agentic_rl_infra_lab.learner_metrics import LearnerTrace, summarize_learner_traces  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--updates", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


class _Phase:
    """cuda.synchronize 边界内的一段墙钟计时，保证 GPU 相位耗时被真实计入。"""

    def __init__(self, torch) -> None:
        self._torch = torch

    def time(self, function):
        self._torch.cuda.synchronize()
        start = time.perf_counter()
        result = function()
        self._torch.cuda.synchronize()
        return time.perf_counter() - start, result


def _old_log_prob_pass(torch, model, input_ids, target_mask, world_size) -> None:
    """在训练 forward 之前，用 no_grad 重算一遍 old log-prob（真实 learner 的独立相位）。"""

    with torch.no_grad():
        fsdp._compute_response_only_loss(model, input_ids, target_mask, world_size)


def _publish_gather(model) -> None:
    """把全部分片参数 all-gather 成完整权重，模拟发布相位的通信成本。"""

    for parameter in model.parameters():
        parameter.full_tensor()


def _run_update(torch, model, optimizer, tokenizer, rank, local_rank, world_size, update_index):
    phase = _Phase(torch)

    prep_seconds, batch = phase.time(
        lambda: fsdp._build_response_only_batch(tokenizer, rank, local_rank)
    )
    input_ids, target_mask = batch

    log_prob_seconds, _ = phase.time(
        lambda: _old_log_prob_pass(torch, model, input_ids, target_mask, world_size)
    )

    def _forward_backward():
        optimizer.zero_grad(set_to_none=True)
        loss = fsdp._compute_response_only_loss(model, input_ids, target_mask, world_size)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        return loss

    forward_backward_seconds, loss = phase.time(_forward_backward)
    optimizer_seconds, _ = phase.time(optimizer.step)
    publish_seconds, _ = phase.time(lambda: _publish_gather(model))

    # token 分母：每 rank 一条样本，全局 token 数 = 单 rank token 数 × world_size。
    local_tokens = int(input_ids.numel())
    local_trainable = int(target_mask.sum().item())
    return LearnerTrace(
        rollout_id=update_index,
        rollout_policy_version=update_index,
        trainer_policy_version=update_index + 1,
        samples=world_size,
        model_tokens=local_tokens * world_size,
        trainable_tokens=local_trainable * world_size,
        batch_preparation_seconds=prep_seconds,
        log_prob_seconds=log_prob_seconds,
        forward_backward_seconds=forward_backward_seconds,
        optimizer_seconds=optimizer_seconds,
        weight_publish_seconds=publish_seconds,
    ), loss


def main() -> None:
    args = parse_args()
    fsdp._validate_local_model_path(args.model_path)

    torch, dist, local_rank, rank, world_size, mesh = fsdp._initialize_distributed()
    tokenizer, model = fsdp._load_and_wrap_model(args.model_path, mesh, local_rank, rank)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    traces: list[LearnerTrace] = []
    for update_index in range(args.updates):
        trace, loss = _run_update(
            torch, model, optimizer, tokenizer, rank, local_rank, world_size, update_index
        )
        traces.append(trace)
        if rank == 0:
            print(f"[update {update_index}] loss={loss.item():.6f} {json.dumps(trace.to_dict())}")

    if rank == 0:
        summary = summarize_learner_traces(traces)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(
            "PASSED: learner-phase trace over real FSDP updates "
            f"updates={summary['updates']} "
            f"model_tok/update_s={summary['model_tokens_per_update_second']:.1f}"
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
