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
    # 这是逻辑 rollout engine 的数量，不是 GPU/NCCL rank 数。GPU 进程数由 torchrun 的
    # --nproc_per_node 决定；本实验不会真的启动这些 engine，只用状态机模拟它们收包。
    parser.add_argument("--replicas", type=int, default=2)
    # 每次只同时 materialize 一个 bucket 的完整参数，降低 all-gather 的瞬时显存峰值。
    parser.add_argument("--max-bucket-gib", type=float, default=0.25)
    # 验证传给发布循环的 params_by_name：打印本地分片与 full_tensor() 的完整张量后退出。
    parser.add_argument("--inspect-first-parameter", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _parameter_specs(model) -> list[ParameterSpec]:
    """用全局 numel（DTensor.numel() 返回未分片大小）算出每个参数的完整字节数，无需汇聚。"""

    specs = []
    for name, parameter in model.named_parameters():
        specs.append(ParameterSpec(name=name, bytes=parameter.numel() * parameter.element_size()))
    return specs


def _inspect_first_publish_parameter(params_by_name, specs, rank: int, torch) -> None:
    """验证发布循环实际读取的 DTensor：本地是分片，full_tensor() 后才是完整权重。"""

    spec = specs[0]
    parameter = params_by_name[spec.name]
    if not hasattr(parameter, "to_local"):
        raise RuntimeError(f"FSDP wrapping failed: {spec.name} is not a DTensor")

    local = parameter.to_local()
    # 与 _publish_once() 完全相同的集合通信：所有 rank 都会将自己的分片汇聚成完整张量。
    full = parameter.full_tensor()
    local_sample = local.detach().flatten()[:4].cpu().tolist()
    full_sample = full.detach().flatten()[:4].cpu().tolist()
    local_sum = local.detach().sum(dtype=torch.float32).item()
    full_sum = full.detach().sum(dtype=torch.float32).item()
    assert full.numel() == parameter.numel(), "full_tensor() did not materialize the global parameter"
    assert full.numel() * full.element_size() == spec.bytes, "full tensor size disagrees with ParameterSpec"
    assert local.numel() < full.numel(), "parameter is not sharded across ranks"
    print(
        f"[rank {rank}] {spec.name}: "
        f"local_shape={tuple(local.shape)} local_numel={local.numel()} "
        f"local_sample={local_sample} local_sum={local_sum:.6g}; "
        f"full_shape={tuple(full.shape)} full_numel={full.numel()} "
        f"full_sample={full_sample} full_sum={full_sum:.6g}",
        flush=True,
    )


def _publish_once(model, publisher, buckets, version, params_by_name, torch) -> None:
    """逐桶汇聚完整参数并向每个 replica 记账；all-gather 是所有 rank 一致执行的集合通信。"""

    for bucket in buckets:
        # full_tensor() 是集合通信，所有 rank 必须一致调用；汇聚后只在本地引用再释放，
        # 模拟“把这一桶完整权重发给各 rollout engine”。峰值显存来自这里的临时完整张量。
        gathered = []
        for spec in bucket:
            gathered.append(params_by_name[spec.name].full_tensor())
        for replica in publisher.replicas:
            # 这里只登记 replica 已收到哪些参数，并未发生真实 RPC/网络传输。因此 replicas
            # 增大时，计时主要仍反映 learner 的 all-gather，而不是多副本分发带宽。
            publisher.stage_bucket(replica.name, version, bucket)
        # 当前 bucket 的所有 replica 都已 staging，及时释放完整 tensor，再处理下一桶。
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

    # 这两个结构保留参数的全局名称和完整大小；此时模型参数仍是 FSDP 分片的 DTensor。
    params_by_name = dict(model.named_parameters())
    specs = _parameter_specs(model)

    if args.inspect_first_parameter:
        # 检查的正是下面传入 _publish_once() 的字典；在发布计时前执行，不污染基准。
        _inspect_first_publish_parameter(params_by_name, specs, rank, torch)
        dist.barrier()
        dist.destroy_process_group()
        return

    max_bucket_bytes = int(args.max_bucket_gib * 2**30)
    buckets = plan_parameter_buckets(specs, max_bucket_bytes)
    # 每个 torchrun rank 都创建相同的本地 publisher 状态机。它们不跨 rank 共享状态；一致的
    # all-gather 和确定性循环使每个 rank 都完成同一份发布过程。
    publisher = WeightPublisher(
        tuple(specs), tuple(RolloutReplica(f"rollout-{i}") for i in range(args.replicas))
    )
    version = publisher.next_version

    if rank == 0:
        _assert_all_or_nothing(specs, args.replicas)

    # CUDA 是异步的；先等前面的 kernel/通信结束，避免把它们算进这次发布耗时。
    torch.cuda.synchronize()
    # 重置本 rank 的峰值显存统计，让 max_memory_allocated() 只反映这次发布。
    torch.cuda.reset_peak_memory_stats(local_rank)
    start = time.perf_counter()
    # all-gather 必须由所有 rank 按相同 bucket 顺序执行，不能只由 rank 0 运行。
    _publish_once(model, publisher, buckets, version, params_by_name, torch)
    # 只有每个逻辑 rollout replica 已 staging 全部参数时才会成功；否则抛出 RuntimeError，
    # 所有 replica 继续停在旧 active_version，避免一次生成混用新旧权重。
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
