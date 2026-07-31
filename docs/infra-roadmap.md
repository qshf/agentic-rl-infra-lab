# Infra 迭代路线图

本项目负责 learner 的执行基础设施；`slime-agentic-zero-repro` 负责 Agent rollout、reward、GRPO
和训练主循环的算法语义。两边通过 learner 输入 ABI 和权重发布协议连接。

| 版本 | 主题 | 理论产物 | 可执行验收 |
|---|---|---|---|
| V10 | learner 输入 ABI | causal target 坐标、字段对齐、行为策略版本 | `07_learner_batch_contract.py` CPU 契约实验（已完成） |
| V11 | learner 数据面调度 | global/micro batch、梯度累积、DP 长度均衡 | `08_batch_plan_contract.py` CPU 契约实验（已完成） |
| V12 | 权重发布 | FSDP 分片、全量视图、分桶传输、原子版本发布 | `09_weight_publish_contract.py` CPU 状态机实验；GPU 传输 preflight（已完成 CPU 部分） |
| V13 | checkpoint 与恢复 | 分片 model/optimizer/scheduler/RNG 状态、恢复游标 | `10_checkpoint_manifest_contract.py` CPU 契约实验；FSDP checkpoint smoke test（已完成 CPU 部分） |
| V14 | 性能观测 | learner 阶段计时、关键路径、端到端指标边界 | `11_learner_trace_contract.py` CPU 分母与阶段检查（已完成） |

## 边界

- 算法项目决定 reward、advantage、PPO/GRPO objective，以及何时允许消费旧策略 rollout。
- infra 不重算这些量；它验证字段、布局、版本和分片执行不会改变其含义。
- 算法项目决定“何时发布权重”；infra 负责“怎样将分片权重完整、可追溯地发布到 rollout 引擎”。

## 依赖顺序

```text
V10 learner ABI
  -> V11 batch 与 DP 调度
  -> V12 权重发布
  -> V13 checkpoint/restart
  -> V14 性能观测
```

每一版先提供不依赖 GPU 的语义实验；只有该实验通过，才将同一不变量带入 FSDP、NCCL 或真实模型。
