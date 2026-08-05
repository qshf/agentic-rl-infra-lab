# 第 11 课：learner 慢在数据、计算还是发布

## 这课解决什么

第 5 课的单卡基线测量训练计算吞吐。本课将真实 learner update 分成可行动的阶段，避免把所有时间
都标成“GPU 利用率低”：

```text
batch preparation -> log-prob -> forward/backward -> optimizer -> weight publish
```

这些阶段的修复方式不同：长度均衡改善 batch preparation，attention/kernel 改善 forward/backward，
optimizer offload 或分片影响 optimizer，bucket 与网络影响 weight publish。

## 两个时间分母

```text
learner_update_seconds
  = batch_preparation + log_prob + forward_backward + optimizer

learner_end_to_end_seconds
  = learner_update_seconds + weight_publish
```

`model_tokens_per_update_second` 用第一个分母，回答 learner 消费算法样本的速度。
`trainable_tokens_per_compute_second` 只用 `forward_backward + optimizer`，回答模型训练计算本身的速度。
不要将两者混写成一个“tokens/s”。发布若与下一轮 rollout 同步发生，也必须单独记录；是否能与 rollout
overlap 是算法/调度层的决定。

## 与算法项目的指标连接

每条 trace 带有 `rollout_id`、`rollout_policy_version` 与 `trainer_policy_version`。算法项目可用相同
三元组关联 generation/tool wait；infra 不解释 reward，却能定位一条旧策略 trajectory 在 learner 侧
消耗了多少时间、发布新版本花了多久。

聚合多次 update 时应先累加 token 和秒数，再除一次。直接平均每轮 tokens/s 会给短小或异常快的 update
过高权重。

## 实验一：CPU 阶段与分母契约

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/11_learner_trace_contract.py
```

实验构造两条 trace，验证阶段时间相加、发布时间单列，以及汇总率使用总 token / 总秒数。

## 实验二：真实 FSDP2 learner trace

```bash
torchrun --standalone --nproc_per_node=2 \
  scripts/11_fsdp_traced_step_gpu.py \
  --model-path /models/Qwen3-0.6B \
  --updates 3
```

这个实验复用第 2 课的 response-only 更新，把真实 GPU 路径拆成 batch preparation、old log-prob、
forward/backward、optimizer 和 weight publish 五个阶段。每次 update 生成一条 `LearnerTrace`，最后仍按
CPU 契约规定的“总 token / 总秒数”聚合，而不是平均每轮 rate。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| 更新吞吐低而计算吞吐正常 | 数据准备、log-prob 或发布阶段占用过多 |
| 计算吞吐低 | sequence/activation、attention kernel、optimizer 或硬件问题 |
| 平均 tokens/s 与总量不一致 | 错误地平均了 per-update rate |
| policy version gap 不可追踪 | trace 没有接收算法侧的版本元数据 |
