# 第 9 课：learner 怎样发布新权重

## 这课解决什么

算法侧决定何时允许 rollout 使用新策略；infra 负责把 learner 的新权重传给一个或多个 rollout
engine。对于 FSDP，learner 的参数通常是分片的，而 rollout engine 需要一份可推理的完整权重视图。

因此一次发布不是简单的 `engine.version += 1`：

```text
FSDP local shards
  -> 为待发布参数形成完整 tensor 视图
  -> 按内存预算分桶传输
  -> 每个 engine staging
  -> 所有 engine 收齐后原子 activate(version)
```

## 分桶解决什么，不解决什么

大模型不能一次把所有完整参数同时放进传输缓冲区。按 bucket 传输限制峰值内存和单次 RPC/NCCL 消息
大小。参数通常保持完整，单个超大 tensor 可以独占一个 bucket。

分桶只改变传输粒度，不允许 rollout engine 在只收到一半参数时切换版本。否则同一次生成可能混用
旧 embedding 和新 decoder 层，policy version 不再有明确定义。

## staging 与激活

每个 rollout replica 维护两种状态：

```text
active version: 当前可以处理请求的完整权重
pending version: 已收到部分 bucket、但尚不可见的下一版权重
```

只有每个 replica 都收到该版本的全部参数后，publisher 才能 commit；commit 前失败应保持所有
replica 的 `active_version` 不变。这是 infra 的原子性条件。它不规定何时调用 commit，也不判断旧
rollout 能否被算法接受。

## 实验：CPU 状态机

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/09_weight_publish_contract.py
```

实验先只向 `engine-0` 传完全部 bucket，并确认 commit 被拒绝、两个 engine 仍停留在版本 0；随后
向 `engine-1` 补齐 bucket，确认两个 engine 同时切到版本 1。

## 实验：真实 FSDP2 GPU 路径

```bash
torchrun --standalone --nproc_per_node=2 \
  scripts/09_fsdp_weight_publish_gpu.py \
  --model-path /models/Qwen3-0.6B \
  --replicas 2 \
  --max-bucket-gib 0.25
```

这个实验复用第 2 课的真实 Qwen/FSDP2 模型，逐 bucket all-gather 分片参数，再驱动与 CPU 实验相同的
`WeightPublisher` 状态机。它验证真实 NCCL 汇聚成本、峰值显存和全体 replica 原子激活，但 rollout
replica 仍是本地状态机，不包含真实 SGLang 网络传输。

## 映射到真实实现

- FSDP 分片参数需要临时成为完整 tensor；
- tensor 或 distributed 传输可以替换本课的 CPU metadata；
- rollout engine 可以并行 stage，但必须在完整版本准备后才让新请求可见；
- 记录发布版本和耗时，供算法项目关联 trajectory 的行为策略版本。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| 某 engine 先切版本 | 缺少全体 replica 的 commit 屏障 |
| 参数重复、遗漏或来自错误版本 | bucket 元数据和 staging 状态机错误 |
| 发布时 GPU 峰值暴涨 | bucket 太大，或完整参数视图未及时释放 |
