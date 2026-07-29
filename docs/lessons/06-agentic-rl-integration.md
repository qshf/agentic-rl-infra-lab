# 第 6 课：把实验接回 Agentic RL

## 这课解决什么

前五课分别验证了数据、FSDP、多卡通信、packed attention 和度量。现在才适合把它们接回你已经
能跑通的最小 Agentic RL。

不要一次接入完整 GRPO、rollout、FSDP 和 packing。推荐顺序如下：

```text
固定 trajectory 文件
  -> 单卡 train-only step
  -> 两卡 FSDP train-only step
  -> packed attention train-only step
  -> 异步 rollout + learner
  -> policy 权重发布与版本检查
```

## 每一步新增什么，保持什么不变

| 步骤 | 新增内容 | 必须保持不变 |
|---|---|---|
| 单卡 train-only | 真实 trajectory 到 loss | 旧 SFT/最小 RL loss 数值 |
| FSDP | 参数和 optimizer 分片 | 单卡与多卡梯度方向、一次 update |
| packed attention | token 拼接与 `cu_seqlens` | padding reference 的输出和梯度 |
| 异步 rollout | 队列与并发 | sample 的 policy version、loss 对齐 |
| 权重发布 | learner 到 rollout 同步 | rollout 使用的版本可追溯 |

## 最小验收清单

- `loss_mask` 没有覆盖 prompt、工具返回或 padding。
- rollout 的 `old_log_probs` 与训练 token 一一对应。
- 每个 batch 记录 policy version。
- packed 路径与 padding reference 做过 loss/gradient 对照。
- 指标能区分 rollout、learner、同步、等待。

## 接下来读什么

当你需要定位 RTX 5090 上的 attention backend、cuDNN 或 FA4 问题时，再阅读
[Blackwell 后端决策](../03-blackwell-megatron-packing-decision.md)。它是实验记录，不是第 0
课的前置阅读。
