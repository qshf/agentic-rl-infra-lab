# Agentic RL 训练基础设施：入门路线

这套材料假定你已经会 SFT，也已经跑通一个最小 Agentic RL 流程。目标不是立刻搭建完整
Megatron 集群，而是先能回答这些问题：

1. rollout 产生的一条 trajectory 怎样变成正确的训练 loss？
2. 模型为什么会显存不足，FSDP 到底解决什么？
3. 多卡为什么需要通信组，DP 和 TP 有何不同？
4. 变长 trajectory 怎样不靠 padding 训练？
5. 一次 RL iteration 慢，到底慢在 rollout、训练还是同步？

每一课只讲一个问题，并附一个独立实验。**先完成前一课的实验，再读下一课。**

实验代码统一放在仓库根目录的 `scripts/` 下，文件名前缀就是对应课程编号；第 0、6 课没有独立脚本。

| 顺序 | 理论课 | 实验 | 通过后你知道什么 |
|---|---|---|---|
| 0 | [开始前的地图](lessons/00-start-here.md) | 无 GPU | 学习顺序和名词边界 |
| 1 | [trajectory 与 loss](lessons/01-trajectory-and-loss.md) | [`01_packing_contract.py`](../scripts/01_packing_contract.py) | 什么 token 应训练，packing 不能改变 loss |
| 2 | [显存与 FSDP](lessons/02-memory-and-fsdp.md) | [`02_fsdp_one_step.py`](../scripts/02_fsdp_one_step.py) | FSDP 分片的对象和验证方式 |
| 3 | [多卡通信组](lessons/03-parallel-groups.md) | [`03_rank_topology.py`](../scripts/03_rank_topology.py) | DP/TP 是不同的通信组 |
| 4 | [packed attention](lessons/04-packed-attention.md) | [`04_megatron_te_thd_spike.py`](../scripts/04_megatron_te_thd_spike.py) | `cu_seqlens` 如何隔离样本 |
| 5 | [吞吐定位](lessons/05-throughput.md) | [`05_throughput_baseline.py`](../scripts/05_throughput_baseline.py) | 如何测而不是猜瓶颈 |
| 6 | [接回 Agentic RL](lessons/06-agentic-rl-integration.md) | train-only step | 怎样逐步接入真实 rollout |
| 7 | [learner 输入 ABI](lessons/07-learner-input-abi.md) | [`07_learner_batch_contract.py`](../scripts/07_learner_batch_contract.py) | 算法字段如何与 causal learner target 对齐 |
| 8 | [batch 计划](lessons/08-batch-planning.md) | [`08_batch_plan_contract.py`](../scripts/08_batch_plan_contract.py) | global batch 如何拆成 DP microbatch |
| 9 | [权重发布](lessons/09-weight-publishing.md) | [`09_weight_publish_contract.py`](../scripts/09_weight_publish_contract.py) | learner 如何完整且原子地发布新权重 |
| 10 | [checkpoint 与恢复](lessons/10-checkpointing.md) | [`10_checkpoint_manifest_contract.py`](../scripts/10_checkpoint_manifest_contract.py) | 分布式训练如何可恢复地继续 |
| 11 | [learner 性能观测](lessons/11-learner-observability.md) | [`11_learner_trace_contract.py`](../scripts/11_learner_trace_contract.py) | learner 内部每个阶段的耗时和分母 |
| 12 | [复习地图](lessons/12-review-map.md) | 无 GPU | 将数据、并行、调度、发布、恢复和观测串成闭环 |

## 延伸阅读

- [FSDP 原理与超大模型初始化](fsdp-principles-large-model-initialization.md)：FSDP 参数生命周期、
  meta 初始化和分布式 checkpoint 的独立说明。

## 最重要的学习原则

- FSDP、packing、TP 是三件不同的事。每次实验只验证其中一件。
- GPU 上“没有报错”不等于训练正确。每个实验都有明确的 parity、梯度或通信验收条件。
- 先做 correctness，再测性能。错误的优化没有价值。
- 遇到陌生缩写时，先回到对应小课；不要跳到 Megatron 源码硬读。

Blackwell、FlashAttention、cuDNN 的版本与实验结论是进阶内容，完成第 4 课后再看
[后端决策记录](03-blackwell-megatron-packing-decision.md)。
