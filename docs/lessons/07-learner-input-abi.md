# 第 7 课：算法数据怎样成为 learner 输入

## 这课解决什么

算法侧决定一条 trajectory 的 reward、advantage 和是否应被使用；learner 基础设施不应重算这些量。
它只接收字段并保证在 causal-LM 对齐、packing、分片和 batch 划分后，它们仍指向同一批预测。

本课定义的边界是：

```text
算法侧：tokens / loss_mask / old_log_probs / advantages / returns / policy_version
                                      |
                                      v
infra：target 对齐 -> 验证 -> packing / DP 划分 -> forward / backward / update
```

## 先统一坐标：token 不是 target

长度为 `T` 的 token 序列会产生 `T - 1` 个 causal prediction：

```text
tokens:  [x0, x1, x2, x3]
logits:  [l0, l1, l2, l3]
targets: [x1, x2, x3]
          ^   ^   ^
          l0  l1  l2 分别预测这些 target
```

因此 learner 的 `target_mask[i]`、`old_log_probs[i]`、`advantages[i]` 和 `returns[i]` 都描述
`targets[i] = tokens[i + 1]`。它们必须有相同长度 `T - 1`。`x0` 没有前驱 logit，不能有对应的
训练 target。

已有第 1 课的教学样本采用 token 对齐布局：`loss_mask` 和 `old_log_probs` 都保留长度 `T`，第 0
项只是占位。进入 learner 前必须统一右移并删除第 0 项，不能只移动其中一个字段。

### `T-1` 不会丢掉 `l0`

这里切掉的是 token 对齐数组的第 0 个**占位值**，不是模型在位置 0 产生的有用 logits。标准
causal-LM loss 可以写成：

```python
next_token_logits = logits[:, :-1]  # l0 到 l(T-2)
targets = tokens[:, 1:]             # x1 到 x(T-1)
```

例如，一条输入由 prompt 和模型生成的回复拼接而成；这里仅训练生成部分：

```text
输入 tokens: [<bos>, "介绍", "你自己",  "我是助手", <eos>]
             \_____ prompt ____/      \___ 生成回复 ___/
```

每个位置的模型输出及其训练目标如下：

| 模型刚读到的 token | 输出 logit | 要预测的下一个 token | `target_mask` |
|---|---:|---|---:|
| `<bos>` | `l0` | `"介绍"` | 0 |
| `"介绍"` | `l1` | `"你自己"` | 0 |
| `"你自己"` | `l2` | `"我是助手"` | 1 |
| `"我是助手"` | `l3` | `<eos>` | 1 |
| `<eos>` | `l4` | 没有后续 token | — |

所以训练对齐后的输出是 `next_token_logits = [l0, l1, l2, l3]`，目标是
`targets = ["介绍", "你自己", "我是助手", <eos>]`。prompt 仍会作为模型输入、参与产生 `l2`；
只是这个示例的 `target_mask` 不对 prompt token 计算 loss。最后一个输入 token `<eos>` 仍保留为
target，由 `l3` 监督；被切掉的是没有后续 target 的 `l4`。

因此 `l0` 仍然用于预测 `x1`。如果 rollout 侧把 log-prob 按 token 位置保存，它的布局是：

```text
tokens:        [x0,          x1,             x2,             ...]
old_log_probs: [0.0, log p(x1|x0), log p(x2|x1), ...]
                ^    ^
                占位 l0 对 x1 的 log-prob
```

进入 learner 时执行 `old_log_probs[1:]`，得到的第一个值正是 `l0` 对 `x1` 的 log-prob；被删除的
只有 `x0` 没有对应前驱预测这一位置的占位值。`target_mask`、`advantages` 和 `returns` 也必须
执行同样的切片，才能与这些预测逐项对应。

## LearnerSample 的最小 ABI

| 字段 | 坐标 | infra 的职责 |
|---|---|---|
| `tokens` | token，长度 `T` | 保留顺序与每条序列边界 |
| `target_mask` | causal target，长度 `T-1` | 只在值为 1 的位置聚合 learner loss |
| `old_log_probs` | causal target，长度 `T-1` | 与当前 log-prob 对齐；其算法含义由上游定义 |
| `advantages` / `returns` | causal target，长度 `T-1` | 作为不透明训练信号随布局移动，不在 infra 重算 |
| `rollout_policy_version` | sample metadata | 记录行为策略版本，支持版本一致性检查 |

`old_log_probs`、`advantages` 和 `returns` 可按算法选择缺省；但只要存在，就不能以错误长度悄悄通过。
同一个 learner batch 默认要求来自单一 rollout policy version。若算法显式允许混合旧数据，必须先在
算法层定义校正与审计规则，不能让 infra 自动猜测。

## 这不属于 infra

- reward 如何得到；
- GRPO/PPO 如何把 reward 变成 advantage；
- 是否接受异步产生的旧策略样本。

这些内容由 `slime-agentic-zero-repro` 的 GRPO 与 rollout 课程定义。infra 只需要保证数据在进入
`forward -> backward -> optimizer step` 前仍然对齐。

## 实验：验证 target 对齐和版本

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/07_learner_batch_contract.py
```

实验构造一段含 context、可训练生成 token 和非训练 token 的序列，并验证：

1. 所有 target-aligned 字段都从 token 位置 1 开始；
2. `target_mask=1` 的位置与 old log-prob 逐项对应；
3. 训练 token 数和 masked mean 只计入这些位置；
4. batch 的行为策略版本可被验证。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| 长度是 `T` 而非 `T-1` | 某个字段仍停留在 token 坐标 |
| old log-prob 与当前 log-prob 不同 token | mask 或 log-prob 右移不一致 |
| batch 混入多个 policy version | 异步队列、缓存或发布边界没有明确记录 |

通过本课后再进入 V11：如何在不改变这些样本语义的前提下，按 DP rank、micro batch 和 token
budget 划分工作量。
