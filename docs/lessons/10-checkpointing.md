# 第 10 课：分布式 checkpoint 怎样真正恢复训练

## 这课解决什么

只保存模型权重只能用于推理或 warm start，不能保证训练从中断处继续。learner checkpoint 至少需要
同时表达：

```text
model       当前参数
optimizer   Adam 等优化器的历史状态
scheduler   当前学习率进度
rng         随机状态
progress    global_step 与 next_rollout_id
topology    写入 checkpoint 时的 world size
```

算法项目负责决定某个 `next_rollout_id` 对应哪批数据；infra 负责将该游标和张量状态一起持久化，避免
恢复后重复或跳过一次 learner update。

## 先写 shard，再发布 manifest

分布式 checkpoint 通常由多个 rank 各自写入 shard。若 rank 0 先写一个“checkpoint 已完成”的文件，
其他 rank 随后失败，恢复程序会看见一个不完整 checkpoint。

正确的发布顺序是：

```text
all ranks durable-write model/optimizer/scheduler shards
             -> barrier / backend completion
             -> atomically write manifest
```

manifest 是恢复入口，记录 schema、训练游标、world size 以及哪些组件存在。它不能替代 tensor shard，
但能阻止“只有 model，没有 optimizer/RNG”的伪恢复。

## world size 改变不是普通 load

FSDP state dict 的布局与 world size 有关。以不同 world size 恢复时，必须由支持 reshard 的 checkpoint
backend 重建目标分片；不能把旧 rank 0 的 shard 当作新 rank 0 的完整状态。manifest 应记录原 world
size，并要求调用方显式开启 reshard 策略。

## 实验：manifest 的原子发布与恢复校验

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/10_checkpoint_manifest_contract.py
```

实验写入并读取一个 CPU manifest，确认 `global_step`、`next_rollout_id` 和四类必需组件完整保留；随后
验证不同 world size 的恢复会在未声明 reshard 支持时被拒绝。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| 恢复后学习率或 loss 曲线突变 | optimizer/scheduler state 未保存或未加载 |
| 恢复后重复 rollout 或跳过数据 | `next_rollout_id` 未和 checkpoint 同步写入 |
| world size 改变后参数错误 | backend 不支持重分片，或未显式启用它 |
| manifest 存在但 shard 缺失 | manifest 在所有 rank 写完前被发布 |
