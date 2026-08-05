"""第 9 课 GPU 实验：FSDP2 分片参数 all-gather → 分桶 → 版本化发布计时。

用两卡 torchrun 启动。它复用 ``02_fsdp_one_step`` 的真实模型加载与 FSDP2 分片，然后把
learner 侧“把新权重发布给 rollout”的过程做实：

1. 按参数真实字节数分桶（复用 ``plan_parameter_buckets``，保持张量完整）。
2. 逐桶 all-gather 出完整参数（真实 NCCL 通信，等价于发布前汇聚分片）。
3. 驱动 ``WeightPublisher`` 的全或无状态机向多个 rollout replica 分发。
4. 只有所有 replica 收齐所有桶后才激活新版本，并测量发布耗时与峰值显存。

这条实验只验证“发布语义 + 真实汇聚成本”，不引入真实 SGLang；rollout replica 的接收用
状态机记账代替，因此传输时间只覆盖 learner 侧的 all-gather。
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
from agentic_rl_infra_lab.weight_publishing import (  # noqa: E402
    ParameterSpec,
    RolloutReplica,
    WeightPublisher,
    plan_parameter_buckets,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--replicas", type=int, default=2)
    parser.add_argument("--max-bucket-gib", type=float, default=0.25)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _parameter_specs(model) -> list[ParameterSpec]:
    """用全局 numel（DTensor.numel() 返回未分片大小）算出每个参数的完整字节数，无需汇聚。"""

    specs = []
    for name, parameter in model.named_parameters():
        specs.append(ParameterSpec(name=name, bytes=parameter.numel() * parameter.element_size()))
    return specs


def _publish_once(model, publisher, buckets, version, params_by_name, torch) -> None:
    """逐桶汇聚完整参数并向每个 replica 记账；all-gather 是所有 rank 一致执行的集合通信。"""

    for bucket in buckets:
        # full_tensor() 是集合通信，所有 rank 必须一致调用；汇聚后只在本地引用再释放，
        # 模拟“把这一桶完整权重发给各 rollout engine”。峰值显存来自这里的临时完整张量。
        gathered = [params_by_name[spec.name].full_tensor() for spec in bucket]
        for replica in publisher.replicas:
            publisher.stage_bucket(replica.name, version, bucket)
        del gathered


def _assert_all_or_nothing(specs, replicas: int) -> None:
    """用一个一次性 publisher 证明：任一 replica 缺桶时不得提交（GPU 侧也复用同一不变量）。"""

    probe = WeightPublisher(tuple(specs), tuple(RolloutReplica(f"probe-{i}") for i in range(replicas)))
    version = probe.next_version
    only_bucket = tuple(specs)
    probe.stage_bucket("probe-0", version, only_bucket)  # 只喂第一个 replica
    try:
        probe.commit(version)
    except RuntimeError:
        return
    raise AssertionError("publisher committed before every replica staged every parameter")


def main() -> None:
    args = parse_args()
    fsdp._validate_local_model_path(args.model_path)

    torch, dist, local_rank, rank, world_size, mesh = fsdp._initialize_distributed()
    _tokenizer, model = fsdp._load_and_wrap_model(args.model_path, mesh, local_rank, rank)

    params_by_name = dict(model.named_parameters())
    specs = _parameter_specs(model)
    max_bucket_bytes = int(args.max_bucket_gib * 2**30)
    buckets = plan_parameter_buckets(specs, max_bucket_bytes)
    publisher = WeightPublisher(
        tuple(specs), tuple(RolloutReplica(f"rollout-{i}") for i in range(args.replicas))
    )
    version = publisher.next_version

    if rank == 0:
        _assert_all_or_nothing(specs, args.replicas)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(local_rank)
    start = time.perf_counter()
    _publish_once(model, publisher, buckets, version, params_by_name, torch)
    publisher.commit(version)
    torch.cuda.synchronize()
    publish_seconds = time.perf_counter() - start
    peak_bytes = torch.cuda.max_memory_allocated(local_rank)

    total_param_bytes = sum(spec.bytes for spec in specs)
    if rank == 0:
        record = {
            "experiment": "fsdp_weight_publish",
            "model_path": args.model_path,
            "world_size": world_size,
            "rollout_replicas": args.replicas,
            "parameters": len(specs),
            "total_param_gib": total_param_bytes / 2**30,
            "buckets": len(buckets),
            "max_bucket_gib": args.max_bucket_gib,
            "publish_seconds": publish_seconds,
            "peak_memory_gib": peak_bytes / 2**30,
            "published_version": publisher.active_version,
        }
        print(json.dumps(record, ensure_ascii=False, indent=2))
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        assert publisher.active_version == version, "version did not advance after full publish"
        print(
            "PASSED: FSDP weights gathered per bucket and activated atomically "
            f"version={publisher.active_version} buckets={len(buckets)}"
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
