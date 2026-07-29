# 第 1 课：trajectory 怎样变成 loss

## 这课解决什么

Agent 一条轨迹中既有用户 prompt、工具调用和工具返回，也有 policy 真正生成的回答。
通常只希望训练 policy 生成的部分。为此每条样本至少保存：

```text
tokens         输入给模型的 token id
loss_mask      0 表示不训练，1 表示训练
old_log_probs  rollout 时旧策略在每个 token 上的概率信息
reward         这条轨迹得到的评价
```

可以先把 `loss_mask` 理解成阅卷时的“哪些题算分”。token 仍然会参与上下文，但 mask 为 0
的 token 不应直接贡献 loss。

## 一个容易犯的错：按 token 平均

两条轨迹的有效 token 数可以不同。若先把所有 token 混在一起再求平均，长轨迹会在 loss 中
权重更大。这个项目的契约是：**先算每条轨迹自己的 masked mean，再平均所有轨迹。**

这不是唯一可能的 RL 目标，但必须明确选择一种，不能因为数据排布变化而悄悄改变它。

## 实验：不使用 GPU 验证数据契约

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/packing_contract.py
```

你会看到类似：

```text
pack 0: samples=[0, 1] tokens=8 cu_seqlens=[0, 5, 8]
PASSED: data and loss invariants hold.
```

## 观察什么

1. `pack -> unpack` 后，原来的 token、mask、旧 log-prob 和 reward 没有变化。
2. packing 前后 policy objective 相同。
3. 每条样本的 `position_ids` 从 0 重新开始。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| token 或 reward 不一致 | pack/unpack 的边界记录错了 |
| objective 不一致 | mask、sample 权重或 score 对齐错了 |
| position 没重置 | 后续 packed attention 的位置编码会错 |

通过本课只代表**数据层**正确，还没有验证 GPU attention 是否真的隔离样本。第 4 课会验证它。
