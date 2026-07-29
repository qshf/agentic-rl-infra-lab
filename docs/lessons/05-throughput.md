# 第 5 课：怎样知道系统慢在哪里

## 这课解决什么

“GPU 利用率不高”不是诊断结论。Agentic RL 一轮时间至少包括：

```text
rollout 生成 + 工具等待 + learner 训练 + 权重同步 + 空闲等待
```

先把 learner 单独测出来，才能知道慢是否来自训练。

## 只记录三个数字就能起步

| 数字 | 含义 |
|---|---|
| model tokens/s | learner 读到的全部 token / 训练时间 |
| trainable tokens/s | `loss_mask=1` 的 token / 训练时间 |
| peak memory | 这次运行的最高 GPU 显存 |

两个 token/s 都有价值。prompt 很长但不训练时，model tokens/s 高不表示真正训练得多。

## 实验：单卡 learner 基线

```bash
cd /home/ubuntu/agentic-rl-infra-lab
.venv/bin/python scripts/throughput_baseline.py \
  --model-path /home/ubuntu/models/Qwen/Qwen3-0.6B \
  --batch-size 1 --seq-len 512 \
  --output runs/v9_baselines.jsonl
```

## 如何读结果

先固定模型、序列长度和 batch，只修改一个变量，例如 `seq_len`。比较：

- tokens/s 下降但显存上升：通常是 sequence/activation 压力。
- 显存接近上限：先考虑 token budget、checkpointing 或 FSDP。
- learner 很快但整轮仍慢：再测 rollout 和工具等待。

不要在一张被 rollout 服务长期占用显存的 GPU 上做正式吞吐结论。本文已有的 v9 数字只是一条
起点，不是最终性能承诺。
