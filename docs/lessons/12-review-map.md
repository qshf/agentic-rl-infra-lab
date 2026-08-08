# 第 12 课：Agentic RL Infra 复习地图

> **本套课程的主问题**：怎样把 agent 在某个旧策略下生成的变长 trajectory，变成一次**语义正确、显存可承受、分布式可执行、版本可追溯且可恢复**的 learner update？

最重要的不是把每个组件都跑起来，而是始终守住同一条样本语义。基础设施的完整闭环是：

```text
rollout policy v_k
  -> 采样 trajectory（tokens、old_log_probs、reward/advantage、version）
  -> target 对齐与 ABI 验证
  -> DP 划分 / microbatch / packing
  -> forward -> backward -> optimizer（产生 policy v_{k+1}）
  -> 分桶发布完整新权重
  -> rollout 原子切到 v_{k+1}
  -> checkpoint + trace 让该循环可恢复、可定位
```

这份地图把第 0--11 课按因果关系重组。复习时先看问题链，再用后面的对比表和自测题查漏。

## 问题链

### 问题 1：什么是一条可训练的 trajectory？

**思路**：trajectory 不是天然训练样本。它既有 prompt、工具调用和工具返回，也有 policy 实际生成的 token；算法侧还会提供采样时的概率和训练信号。learner 只应接收已经定义好的字段，不能自行猜测 reward 或 advantage。

**结论**：最小输入先有 token 坐标上的 `tokens`、`loss_mask`、`old_log_probs`、`advantages/returns` 和 `rollout_policy_version`；进入 causal LM 后，除 `tokens` 外的逐 token 字段都要转成 target 坐标，形成 `LearnerSample`。

```text
token 坐标，长度 T:
tokens:        x0 x1 ... x(m-1) y0 y1 ... y(n-1)
loss_mask:      0  0 ...   0      1  1 ...   1
old_log_probs: 0.0 0 ...   0    lp(y0) ... lp(y(n-1))

target 坐标，长度 T-1:
next logits:    l0 l1 ... l(T-2)       # logits[:-1]
targets:        x1 x2 ... y(n-1)       # tokens[1:]
target_mask:     0  0 ...   1
old_log_probs:   0  0 ... lp(y(n-1))   # token 字段一律 [1:]
```

`l(m-1)` 预测首个回答 token `y0`，所以它必须保留；删掉的是最后一个没有 target 的 logit。`old_log_probs` 必须来自 rollout 当时的行为策略，而不是 learner 事后重算。详见[第 7 课](07-learner-input-abi.md)。

### 问题 2：loss 到底在平均什么？

**思路**：prompt、工具返回和 padding 虽参与上下文，却不应直接训练。不同 trajectory 的有效回答长度也不同，若把所有有效 token 放在一起平均，长回答会得到更大权重。

**结论**：本项目的目标是“每条 trajectory 等权”：先在样本内部作 masked mean，再对样本作 mean。

$$
\ell_i = \frac{\sum_t m_{i,t}\,\operatorname{nll}_{i,t}}
{\max(\sum_t m_{i,t},1)},
\qquad
J = \frac{1}{B}\sum_{i=1}^{B}\ell_i.
$$

这条规则是算法/数据契约，不由 padding、packing 或 microbatch 的物理布局决定。`old_log_probs`、`advantages`、`returns` 若存在，也必须与同一个 target 和 mask 对齐。详见[第 1 课](01-trajectory-and-loss.md)与[第 7 课](07-learner-input-abi.md)。

### 问题 3：变长轨迹怎样省算力而不串样本？

**思路**：padding 把短序列补到最长长度，浪费 attention 和 activation。packing 将有效 token 首尾相接，但仅拼接 tensor 还不够；attention 必须知道每段边界。

**结论**：`cu_seqlens` 是 packed batch 的语义边界。对 `lengths=[5,3]`，`cu_seqlens=[0,5,8]` 表示区间 `[0,5)` 与 `[5,8)`；每段内部保持 causal attention，段与段之间完全不可见。

```text
原序列 A: A0 A1 A2 A3 A4       B: B0 B1 B2
packed:   A0 A1 A2 A3 A4 B0 B1 B2
边界:     [0,----------------5) [5,----8)
```

在 Transformer Engine 的 THD 约定中，Q/K/V 为 `[T,H,D]`，`cu_seqlens_q/kv` 与 `padding_causal` 一起表达“分段 + 因果”语义。packed forward 与 backward 都应和逐序列 reference 一致。详见[第 4 课](04-packed-attention.md)。

### 问题 4：global batch 怎样在多卡上保持同一个目标？

**思路**：DP 要求所有 rank 以相同节奏进入 collective。固定 batch 下，先确保每卡样本数相同，再用梯度累积降低单次显存；由于长度不同，还要尽量平衡各 rank 的 token 工作量。

**结论**：令 `G` 为 global batch、`D` 为 DP world size、`M` 为每卡 microbatch size，则：

$$
L = G/D, \qquad A = L/M,
$$

并要求 `G % D == 0`、`L % M == 0`。每个 microbatch 应反传 `mean(sample_losses) / A`；漏掉 `/ A` 会将梯度放大 `A` 倍。执行顺序是：

```text
算法 batch
  -> DP partition（跨卡：等样本数 + 尽量均衡 token load）
  -> rank-local microbatches（每卡相同的 A）
  -> packing（卡内：消除 padding）
```

长度均衡解决“谁先在 collective 前空等”，packing 解决“单卡内是否为 padding 计算”；两者不可互相替代。详见[第 8 课](08-batch-planning.md)。

### 问题 5：显存不够或模型太大时，到底该切什么？

**思路**：先区分瓶颈是模型状态、单层参数、模型深度、长上下文，还是 MoE expert。并行名词不是可互换的加速开关，它们切分的对象和通信模式不同。

**结论**：FSDP 主要分片参数、梯度与 optimizer state，使模型常驻状态能放下；计算某个 FSDP 单元时仍会临时 all-gather 完整层，因此它不自动解决长序列 activation OOM。多卡时，process group 是通信契约：组成员、group 创建顺序及 collective 调用顺序都必须一致，否则常见结果是 hang。

详见[第 2 课](02-memory-and-fsdp.md)与[第 3 课](03-parallel-groups.md)。

### 问题 6：learner 更新后，rollout 怎样安全获得新策略？

**思路**：FSDP 平时只让每个 rank 持有本地 shard；rollout 却需要一份完整且同版本的模型。发布过程既有真实 tensor 数据面，也有“什么时候可见”的控制面。

**结论**：所有 learner rank 必须按相同参数顺序参与 `full_tensor()`（all-gather 语义），按完整参数字节数分 bucket，并在 rollout 端先写入 `pending_version`。仅所有 replica 收齐所有 bucket 后，才将新版本原子激活为 `active_version`。

```text
FSDP shard
  -> full_tensor()（所有 rank 共同参与）
  -> bucket（限制完整参数的瞬时显存）
  -> 真实 tensor 传输 + ack
  -> 所有 replica 已完整接收？
       否：保持旧 active_version
       是：原子 activate 新版本
```

`to_local()` 只读取本卡 shard，不通信；`full_tensor()` 才能拼出完整参数，不能用 `all_reduce` 替代。详见[第 9 课](09-weight-publishing.md)。

### 问题 7：中断、异步和性能问题怎样不变成不可解释的故障？

**思路**：一次 learner update 不只包含模型权重。恢复需要 optimizer、scheduler、RNG 与训练游标；性能诊断也不能只看一个 GPU 利用率。

**结论**：checkpoint 应先完成各 rank 的 shard 写入和小状态写入，最后才原子发布 manifest；world size 改变时必须显式走支持 reshard 的 backend。每次 learner update 则应拆分阶段记录，关联 `rollout_id`、rollout 版本与 trainer 版本。

```text
checkpoint: model/optimizer shards -> scheduler/RNG/progress -> manifest

trace: batch preparation -> old log-prob -> forward/backward -> optimizer -> publish
```

详见[第 10 课](10-checkpointing.md)与[第 11 课](11-learner-observability.md)。

## 关键对比表

### 三种坐标不能混

| 坐标 | 长度/形状 | 表示什么 | 典型字段 | 最常见错误 |
|---|---|---|---|---|
| token 坐标 | 单条长度 `T` | 序列中实际出现的 token | `tokens`、采集侧 `loss_mask` / `old_log_probs` | 忘记第 0 token 没有前驱 logit |
| causal target 坐标 | `T-1` | `logit[i]` 对 `tokens[i+1]` 的预测 | `target_mask`、learner 的 old log-prob/advantage/return | 只右移部分字段，导致错位 |
| packed flat 坐标 | 总 token `T_total` | 多条样本拼接后的物理布局 | flat `tokens`、`position_ids`、`cu_seqlens` | 以为拼接天然隔离样本 |

### 并行方式：先问“切什么”

| 方式 | 切分对象 | 核心通信 | 首要解决的问题 | 不能代替什么 |
|---|---|---|---|---|
| DP | batch/样本 | gradient all-reduce（或 reduce-scatter） | 吞吐扩展 | 单层或 activation 放不下 |
| FSDP | 参数、梯度、optimizer state | 层级 all-gather + reduce-scatter | 常驻训练状态放不下 | 单个 FSDP 单元、长序列 activation 过大 |
| TP | 单层张量 | all-gather / reduce-scatter / all-reduce | 单层参数或计算过大 | 不同样本的吞吐扩展 |
| PP | 模型深度 | 相邻 stage P2P | 模型层数/总深度过大 | pipeline bubble |
| CP | 同一条序列 | K/V 交换或 ring 通信 | 长上下文 activation | 不改变 attention 的全序列语义 |
| EP | MoE expert 与路由 token | token all-to-all | MoE expert 状态/计算 | dense Transformer 的必需步骤 |

### 分布式 API：同样是“通信”，结果不同

| 操作 | 输入状态 | 输出状态 | 复习要点 |
|---|---|---|---|
| `to_local()` | 当前 rank 的 DTensor | 本地 shard Tensor | 无通信，只看本卡已有数据 |
| `full_tensor()` | 各 rank 持有不同 shard | 每个参与 rank 有完整 Tensor | all-gather 语义，所有 rank 同序参与 |
| `all_reduce(SUM)` | 每个 rank 一份同形状 Tensor | 每个 rank 得到逐元素规约结果 | 不会拼接 shard，常用于梯度同步 |
| `dcp.load()` | 按当前目标布局准备 state dict | checkpoint 值填入 state dict | `get_state_dict()` 只提供接收布局，不是读 checkpoint |

### 时间分母：不要把所有 tokens/s 混成一个数

| 指标 | 分子 | 分母 | 回答的问题 |
|---|---|---|---|
| `model_tokens_per_update_second` | learner 读到的全部 token | `batch_preparation + log_prob + forward_backward + optimizer` | learner 消费样本有多快？ |
| `trainable_tokens_per_compute_second` | `loss_mask=1` 的 token | `forward_backward + optimizer` | 训练计算本身有多快？ |
| learner end-to-end | 无固定 token 分子 | learner update + weight publish | 发布是否拖慢闭环？ |

多次 update 聚合时，应先累计总 token 与总秒数，再相除；不能直接平均每轮的 rate。详见[第 5 课](05-throughput.md)与[第 11 课](11-learner-observability.md)。

## 容易混淆的断言

| 容易说错 | 正确表述 |
|---|---|
| “packing 改变了 loss。” | packing 只改布局；仍须按 `cu_seqlens` 回到每条样本，保持 trajectory 等权。 |
| “causal mask 能防止 packed 样本串扰。” | 不能。causal mask 仅防未来；跨样本隔离需要 `cu_seqlens`/变长 attention 边界。 |
| “FSDP 后模型就永远不会完整出现。” | FSDP 降低常驻状态；计算当前单元和发布权重时仍可能临时 materialize 完整参数。 |
| “`to_local()` 后再把 shard 聚起来。” | `to_local()` 已得到普通 Tensor；要用 DTensor 的 `full_tensor()` 或相应重分布 API。 |
| “`all_reduce` 可以还原完整参数。” | `all_reduce` 是逐元素规约，不是按位置拼接 shard。 |
| “梯度累积只是多跑几次 backward。” | 固定 batch 下每个 microbatch 必须除以累计步数 `A`，否则目标和有效学习率改变。 |
| “manifest 存在就说明 checkpoint 完整。” | 只有在 shard 和小状态都完成 durable write 后，最后发布 manifest 才能把它作为完成标记。 |
| “版本号只是一条日志。” | `rollout_policy_version` 决定 old log-prob 的含义，也是异步样本可否进入 batch、发布是否完成的审计锚点。 |

## 端到端验收顺序

| 阶段 | 要验证的事实 | 对应课程/脚本 |
|---|---|---|
| 数据契约 | pack/unpack 不丢字段，loss 聚合不变 | [第 1 课](01-trajectory-and-loss.md)，`01_packing_contract.py` |
| 单次分片更新 | FSDP forward/backward/AdamW 真实改变权重 | [第 2 课](02-memory-and-fsdp.md)，`02_fsdp_one_step.py` |
| 拓扑 | group 成员和 collective 顺序正确 | [第 3 课](03-parallel-groups.md)，`03_rank_topology.py` |
| packed attention | 输出和 Q/K/V 梯度与逐序列 reference 一致 | [第 4 课](04-packed-attention.md)，`04_megatron_te_thd_spike.py` |
| learner 基线 | token/s 与 peak memory 有明确基准 | [第 5 课](05-throughput.md)，`05_throughput_baseline.py` |
| RL 输入 | target 对齐、old log-prob 与 version 可验证 | [第 7 课](07-learner-input-abi.md)，`07_learner_batch_contract.py` |
| batch 计划 | 每卡等样本数、等累计次数且长度均衡 | [第 8 课](08-batch-planning.md)，`08_batch_plan_contract.py` |
| 权重发布 | 未收齐 bucket 时不切新版本 | [第 9 课](09-weight-publishing.md)，`09_weight_publish_contract.py` |
| 恢复 | manifest、训练游标与 reshard 门禁正确 | [第 10 课](10-checkpointing.md)，`10_checkpoint_manifest_contract.py` |
| 观测 | 阶段时间及聚合分母正确 | [第 11 课](11-learner-observability.md)，`11_learner_trace_contract.py` |

## 核心洞见

1. **语义先于优化**：loss mask、causal target 对齐、样本权重和 policy version 是训练目标的一部分；FSDP、packing 和 microbatch 都不能改变它们。
2. **布局转换必须保留身份**：token 右移、packing、DP 划分、checkpoint shard 与权重 bucket 都是在重排或拆分数据；每一步都要能回答“它仍属于哪条 trajectory、哪个版本、哪个边界”。
3. **分布式正确性是集体约束**：一张卡局部看起来合理不足以证明正确。group 创建、collective、`full_tensor()`、DCP 保存/加载都要求所有相关 rank 协作。
4. **版本是闭环的连接词**：`old_log_probs` 依赖 rollout 版本，learner 用该数据得到新版本，rollout 只有完整拿到新版本后才可继续生成。没有版本边界，就无法解释异步训练。
5. **可观测性和恢复不是收尾功能**：trace 将瓶颈定位到可行动阶段，checkpoint 将一次 update 的张量状态与算法游标共同冻结；两者决定系统能否长期运行。

## 上接 / 下启

- **上接算法课程**：算法侧定义 reward、advantage、PPO/GRPO objective 及是否允许混合旧样本；infra 不重算这些量，只保证它们和 target、mask、版本一起安全移动。
- **本课程内部顺序**：第 0--6 课建立“数据正确、模型放得下、通信正确、attention 正确、度量正确”的最小实验面；第 7--11 课将其扩展为可接入异步 Agentic RL 的 ABI、调度、发布、恢复和观测闭环。
- **下一步实践**：按[第 6 课](06-agentic-rl-integration.md)的顺序逐层接入：固定 trajectory 的单卡 train-only，再到 FSDP、packed attention、异步 rollout，最后启用权重发布与版本检查。每层只新增一个变量，并保留上一层的数值或版本不变量。

## 一分钟自测

1. 为什么 `logits[:-1]` 和采集字段 `[1:]` 不是同一件事？
2. 为什么 global token mean 会改变 trajectory 的权重？
3. `cu_seqlens=[0,5,8]` 对 flat 下标 6 的 query 限制了哪些 key？
4. 为什么 DP 长度均衡发生在 packing 之前？
5. FSDP 的 `full_tensor()` 与梯度 `all_reduce` 分别在拼什么或规约什么？
6. 为什么所有 rank 都必须进入同一个 `full_tensor()` 或 collective？
7. 为什么权重与 checkpoint 都需要“先写完整，再发布可见标记”？
8. learner update 慢但 compute throughput 正常时，应优先排查哪些阶段？

能用本页的术语连贯回答这八题，就已经掌握了从 trajectory 到可运行 Agentic RL learner 的主干。
