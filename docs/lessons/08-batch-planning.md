# 第 8 课：global batch 怎样变成多卡 microbatch

## 这课解决什么

算法侧给 learner 一批已完成 reward/advantage 计算的样本。infra 要决定每张 DP GPU 处理哪些样本、
每张卡做几次 backward 才执行一次 optimizer step。这个问题不改变算法目标，却会改变显存、空转和
吞吐。

本课讨论固定样本数 batch。令：

```text
G = global batch size（本轮 learner 消费的 sample 数）
D = data-parallel world size
M = 每个 rank 的 micro batch size
L = G / D（每个 rank 的 local batch size）
A = L / M（gradient accumulation steps）
```

有效配置必须满足 `G % D == 0` 且 `L % M == 0`。所有 DP rank 必须执行相同的 `A` 次
microbatch；否则某些 rank 会提前进入下一次 collective，训练会挂起。

## 梯度累积不改变固定 batch 的目标

第 1 课定义每条样本先做 masked mean，再对样本求 mean。固定 batch 中，每个 microbatch 有相同的
`M` 条样本时，rank 的一次 optimizer step 等价于：

```text
for each microbatch:
    backward(mean(sample_losses_in_microbatch) / A)
optimizer.step()
```

DP 的梯度平均后，得到全局 `G` 条样本的 mean。漏掉 `/ A` 会让梯度随累积次数放大；改成按全部 token
直接平均则会违背第 1 课的“每条 trajectory 等权”契约。

## 长度均衡与 packing 是两层操作

`pack_sequences` 解决的是：一张卡内如何拼接变长序列、减少 padding。

DP 长度均衡解决的是：不同 GPU 的 token 工作量不能差太多，否则快卡会在 collective 前等待慢卡。
本课的 planner 先保证每个 rank 得到相同 sample 数，再按序列长度贪心均衡 token load；随后才为每个
rank 生成同数目的 microbatch。它只重排索引，不改 `LearnerSample` 内的字段。

```text
算法 batch -> DP partition（跨卡均衡） -> rank-local microbatches -> packing（卡内）
```

## 动态 token batch 是下一步扩展

当启用 `max_tokens_per_gpu` 时，每个 microbatch 的 sample 数可以不同。此时不能继续套用本课的
`micro_loss / A`，必须显式定义：

- 每个 microbatch 对全局样本 mean 的权重；
- 负载较少的 rank 如何补空 microbatch 以对齐 collective 次数；
- 真实 token 数与 trainable token 数分别如何记录。

因此动态 batch 应在 V11 的固定路径通过后单独接入；“GPU 没 OOM”不是分母正确的证据。

## 实验：生成固定 batch 的 DP 计划

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/08_batch_plan_contract.py
```

实验验证：

1. 每个 rank 得到相同数量的 sample；
2. 每个 rank 执行相同数量的 gradient accumulation step；
3. 每个 sample 恰好被一个 rank 的一个 microbatch 消费；
4. 长序列被分散到不同 rank，DP token load 保持接近。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| `G` 不能整除 `D` | 全局 batch 与 world size 配置不兼容 |
| `L` 不能整除 `M` | 需要调整 micro batch 或 global batch |
| 某 sample 重复或丢失 | 分区/微批索引映射错误 |
| rank token load 差异很大 | 长度均衡策略或输入排序错误 |
