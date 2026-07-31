# V10-V14 工作记录

## 背景与边界

本次先明确两个项目的职责：

```text
slime-agentic-zero-repro：Agent rollout、reward、GRPO/PPO、训练循环语义
agentic-rl-infra-lab：learner 输入、batch/分片/通信、权重发布、checkpoint、性能观测
```

因此 infra 不再重复推导 reward 或 policy objective。它将算法侧产生的字段视为输入，并验证这些字段
在 causal target 对齐、变长重排、多卡执行和状态恢复后仍保持原有含义。

完整的后续顺序见 [infra 迭代路线图](infra-roadmap.md)。

## 本次交付

| 版本 | 交付 | 验证的不变量 |
|---|---|---|
| V10 | `LearnerSample`、第 7 课、`07_learner_batch_contract.py` | token 坐标统一转换为 `T-1` causal target 坐标；mask、old log-prob 和训练信号同步右移；batch 可检查 rollout policy version。 |
| V11 | DP batch planner、第 8 课、`08_batch_plan_contract.py` | 每条样本恰好由一个 rank/microbatch 消费；每个 rank 保持相同 local sample 数和梯度累积步数；长度尽量均衡。 |
| V12 | 参数 bucket/发布状态机、第 9 课、`09_weight_publish_contract.py` | 所有 rollout replica 收齐下一版本的全部参数前，不得激活部分新权重。 |
| V13 | checkpoint manifest、第 10 课、`10_checkpoint_manifest_contract.py` | model、optimizer、scheduler、RNG、训练游标和写入 world size 必须可恢复、可审计。 |
| V14 | learner phase trace、第 11 课、`11_learner_trace_contract.py` | batch、log-prob、forward/backward、optimizer 和发布分别计时；聚合吞吐使用总 token / 总秒数。 |

所有上述实验均为无 GPU 的 CPU 契约实验，对应模块位于 `src/agentic_rl_infra_lab/`，并通过
`tests/test_cpu_labs.py` 覆盖核心规则。

## 同步改进

- `scripts/05_throughput_baseline.py` 按配置、GPU/模型准备、合成 batch、训练 step、计时、指标和落盘
  拆分，保持既有命令行参数和 JSON 输出 schema。
- 第 5 课补充 learner 的定义，明确其只负责训练而不负责 rollout 或工具调用。
- 教材目录已加入第 7 至第 11 课，README 已标出新增脚本与路线图。

## 验收

本地执行：

```bash
python3 scripts/07_learner_batch_contract.py
python3 scripts/08_batch_plan_contract.py
python3 scripts/09_weight_publish_contract.py
python3 scripts/10_checkpoint_manifest_contract.py
python3 scripts/11_learner_trace_contract.py
pytest -q
```

结果：五个契约脚本均通过；`pytest -q` 为 `9 passed`。

## 未完成的 GPU 集成

V12 与 V13 的 CPU 实验刻意只验证语义，不伪造 CUDA/NCCL 行为。后续在 5090 环境补充：

1. FSDP 分片参数汇聚、按 bucket 向 rollout engine 传输，并测量发布耗时和峰值显存。
2. 基于 `torch.distributed.checkpoint` 的两卡保存、加载与可选 world-size 变更恢复 smoke test。
3. 将 V14 trace 接入真实 FSDP train step 和算法项目的 rollout 指标，按 rollout/policy version 关联。

这些 GPU 实验只能在前述 CPU 不变量持续通过的前提下加入。
