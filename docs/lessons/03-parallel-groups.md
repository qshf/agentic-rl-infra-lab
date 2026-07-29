# 第 3 课：多张 GPU 为什么要分组

## 这课解决什么

四张 GPU 不会因为同时启动就自动形成正确的并行训练。不同并行方式需要不同的通信组。

先只理解两个维度：

| 名词 | 切开什么 | 为什么通信 |
|---|---|---|
| DP，数据并行 | 不同样本 | 汇总各卡梯度 |
| TP，张量并行 | 同一层的矩阵 | 拼回同一层的计算结果 |

例如 4 卡设置 `DP=2, TP=2`：

```text
TP groups: [0,1]  [2,3]      同一份模型的一层由两卡合作
DP groups: [0,2]  [1,3]      两份模型副本训练不同数据后同步
```

PP 是按层切模型，CP 是按长序列切 attention，EP 是按 MoE expert 切模型。当前 dense Qwen
实验都不需要它们。

## 实验 A：先在 CPU 上看分组

```bash
python3 scripts/rank_topology.py --dry-run --dp 2 --tp 2
```

先手画出上面的四个 group。能画出来，才进入 GPU 实验。

## 实验 B：四张卡实际通信

```bash
.venv/bin/torchrun --standalone --nproc_per_node=4 \
  scripts/rank_topology.py --dp 2 --tp 2
```

每个 group 做一次 `all_reduce(rank)`。例如 group `[0,2]` 的结果应为 `2`，因为 `0 + 2 = 2`。

## 通过标准

```text
PASSED: all conceptual groups were materialized as NCCL collectives.
```

这不是完整 Megatron，但它验证了 Megatron 依赖的基本事实：每个 rank 加入了正确的通信组，
并且 collective 的参与者一致。
