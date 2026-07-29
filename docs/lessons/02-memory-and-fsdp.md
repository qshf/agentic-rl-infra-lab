# 第 2 课：显存不足时，FSDP 做了什么

## 这课解决什么

训练显存主要来自三类东西：

| 类别 | 直觉 |
|---|---|
| 参数 | 模型本身的权重 |
| optimizer state | Adam 为每个参数保存的历史量 |
| activation | forward 为 backward 暂存的中间结果 |

长 trajectory 常使 activation 变大；大模型常使参数和 optimizer state 变大。先区分这两类，
才能决定该用 FSDP、activation checkpointing，还是减少 token budget。

## FSDP 的一句话解释

普通数据并行中，每张卡都保存完整模型。FSDP 把参数、梯度和 optimizer state 分到多张卡上。
需要计算某一层时，卡之间临时凑齐这层参数；算完再把结果分回去。

```text
DDP:  GPU0 有完整模型，GPU1 也有完整模型
FSDP: GPU0 和 GPU1 各有模型的一部分
```

FSDP 的首要收益是“模型放得下”，不是保证 step 更快。

## 实验：两张卡完成真实 Qwen 一步训练

服务器已经有模型时运行：

```bash
cd /home/ubuntu/agentic-rl-infra-lab
.venv/bin/torchrun --standalone --nproc_per_node=2 \
  scripts/fsdp_one_step.py --model-path /home/ubuntu/models/Qwen/Qwen3-0.6B
```

## 通过标准

日志末尾应包含：

```text
PASSED: FSDP2 real-model update
```

它表示：NCCL 能通信、Qwen 完成 forward/backward、梯度可用、AdamW 的确改变了权重，而且
每个 rank 只保留参数分片。

## 本课刻意不做什么

- 不做 packing。
- 不做 rollout。
- 不测速度。

这样失败时能明确判断是 FSDP 环境、模型路径、NCCL，还是 loss 出错，而不是把问题混在一起。
