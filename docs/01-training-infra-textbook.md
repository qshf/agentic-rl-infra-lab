# Agentic RL Training Infrastructure: Theory to GPU Experiments

## 0. 这门课解决什么

你已经会 SFT，也已有最小 Agentic RL 闭环。下一步不是背诵 FSDP、TP、PP 的定义，而是回答一个更具体的问题：

> 一次 Agent rollout 产生的变长、多轮、带工具边界的 trajectory，怎样在多张 GPU 上被正确地训练，并且知道系统到底慢在哪里？

SFT 的数据通常预先存在；Agentic RL 的训练样本在线生成，且每条轨迹的长度、工具等待时间和所用策略版本都不同。因此系统必须同时保存两类正确性：**学习语义**和**系统语义**。

```text
policy version v
  -> rollout / tools
  -> tokens + loss_mask + old_log_probs + reward
  -> advantage + packed microbatches
  -> distributed learner update
  -> policy version v+1
  -> weight publication to rollout engines
```

学习语义：loss 只作用在 policy 生成的 token，GRPO 的 advantage 仍然属于原来的 sample。系统语义：rollout 必须能说明自己使用的是哪一版权重，且 trainer 与 rollout 的 GPU 使用不能互相掩盖瓶颈。

## 1. 先建立显存与批大小的心智模型

假设参数量为 `P`，bf16 参数和梯度各约 `2P` 字节，Adam 的一阶/二阶状态各约 `4P` 字节。忽略实现细节时，模型状态约为：

```text
parameters + gradients + Adam states ~= 2P + 2P + 8P = 12P bytes
```

activation、临时 all-gather buffer、CUDA allocator 碎片并不在这条近似里，并且会随 batch、序列长度和 checkpointing 改变。它的用途不是估算精确 OOM 点，而是先判断“模型状态”还是“长轨迹 activation”在主导显存。

当只有 DP/DDP 时，每个 rank 都保存完整模型状态。FSDP 把参数、梯度、优化器状态切到 `dp_size` 个 rank；计算某一层前临时 all-gather 参数，反向后 reduce-scatter 梯度。它解决的是**模型状态复制**，不是免费加速。

若一个 step 中每个 DP rank 实际处理一个微批，则近似关系是：

```text
global batch = dp_size * local_microbatch_size * grad_accum_steps
```

packing 后的 local microbatch 不再是“固定几条样本”，而更接近“总 token 不超过预算的一组轨迹”。这就是 Agentic RL 里 `max_tokens_per_gpu` 比固定 sample 数更有意义的原因。

## 2. V7: 变长 trajectory、padding 与 packing

一条训练样本最小需要：

```python
{
    "tokens": [...],
    "loss_mask": [...],       # prompt/tool=0, policy response=1
    "old_log_probs": [...],   # rollout 时的策略概率，长度与 tokens 对齐
    "reward": float,          # 或已计算的 advantage
}
```

### Padding 为什么浪费

长度为 `[100, 400, 900]` 的三条轨迹若组成 dense batch，会执行 `3 * 900` 个位置的计算，但只有 `1400` 个位置是真 token。右 padding 可以保证 loss 正确，却可能大幅浪费 attention 和 activation。

### Packing 的正确含义

packing 是把多条序列拼入一个扁平 token buffer，同时保留边界：

```text
tokens:      [A A A A | B B | C C C]
position_ids:[0 1 2 3 | 0 1 | 0 1 2]
cu_seqlens:  [0,        4,    6,      9]
```

`cu_seqlens` 必须传给 varlen attention，保证 B 看不到 A、C 看不到 B。若只是拼平后调用普通 `[1, total_length]` causal attention，后序样本会读取前序样本，既改变 loss，也污染梯度。这是最危险的“看似跑通”的错误。

此外，RL 的 loss 常为“每条 sample 的 masked mean，再对 sample 求平均”。不能因为 packing 而把它悄悄改成“全部 token 的全局平均”，否则长轨迹会获得更高权重。

### V7 实验顺序

1. `python3 scripts/packing_contract.py`：验证 pack/unpack、position reset、`cu_seqlens` 与 per-sample objective 保持不变。这是数据契约实验，不需要 GPU。
2. `torchrun --standalone --nproc_per_node=2 scripts/fsdp_one_step.py ...`：在真实 Qwen 上执行 FSDP2、NCCL、response-only backward 和 AdamW 一步。
3. 只有安装并验证 varlen attention 后，才把 `packing.py` 的数据结构接到真实模型前向，并和 padding 路径比较 loss/gradient parity 与 tokens/s。

容器化编译和 Blackwell 兼容性见 [Docker 与 FlashAttention 决策](02-docker-flash-attention.md)。
当前 RTX 5090 的最终路线决策见 [Blackwell、FlashAttention 与 Megatron](03-blackwell-megatron-packing-decision.md)。

`fsdp_one_step.py` 故意不宣称已实现 packing；它验证的是 FSDP 后端。把两者分开，出现错误时才能知道是模型并行、loss 还是 attention mask 的问题。

### Offload 是另一个实验

`FSDP CPU offload` 将模型状态在 CPU 与 GPU 间迁移；`offload_train/offload_rollout` 则是训推共卡时的生命周期交接。二者都用吞吐换显存，不能作为“FSDP 是否正确”的验收条件。只有确认模型放不下或必须 colocate 后，才单独做 offload 实验，并记录 CPU RAM、迁移时间和 GPU 空闲时间。

## 3. V8: Megatron 的多维并行

对 dense 模型，先用下面的概念网格：

```text
world_size = DP * TP * PP * CP * EP
```

实际 Megatron 的 group/rank 布局比这个教学网格复杂，还会涉及 sequence parallel、expert tensor parallel 等；但每个维度的“切什么、通信什么、何时需要”必须先说清。

| 维度 | 切分对象 | 主要通信 | 什么时候先考虑 |
|---|---|---|---|
| DP | 样本/批 | gradient all-reduce 或 reduce-scatter | 默认扩吞吐 |
| TP | 单层权重矩阵 | all-reduce / all-gather | 单层和 activation 放不下单卡 |
| PP | Transformer 层深度 | stage 间 point-to-point | 模型很深或必须跨节点分层 |
| CP | token 序列/attention | attention 相关通信 | Agent trajectory 很长，attention activation 是瓶颈 |
| EP | MoE expert | all-to-all | 模型本身是 MoE |

不要把 PP、CP、EP 当成必做清单。对当前小 dense Qwen，最有教学价值的起点是 `TP=2, PP=CP=EP=1`；随后在 4 卡上试 `DP=2, TP=2`。PP 只有在层深或显存实际要求时引入，EP 只有 MoE 才有意义。

运行：

```bash
# 本地理解坐标和 group，不初始化 CUDA
python3 scripts/rank_topology.py --dry-run --dp 2 --tp 2

# 5090 上真的建立 NCCL groups，并在每个 group 做 all-reduce
torchrun --standalone --nproc_per_node=4 scripts/rank_topology.py --dp 2 --tp 2
```

这个实验使用 PyTorch `new_group`，不是 Megatron 的内部 rank generator。它验证的是更底层且不依赖框架的事实：每个 rank 属于哪些通信组、每个 collective 的参与者是谁。之后读 Megatron 的 `parallel_state` 才不会只看到一串 rank。

## 4. V9: 性能不是一个数字

一轮 Agentic RL 的 wall time 至少可拆为：

```text
rollout generation + tool waiting + learner forward/backward/step + weight sync + idle/waiting
```

只记录“总耗时”和“GPU 利用率”不足以定位问题。每轮要记录：

| 层 | 至少记录 |
|---|---|
| rollout | prompt/completion tokens、生成时长、工具等待时长、policy version、p50/p95 trajectory latency |
| learner | processed tokens、trainable tokens、forward/backward/optimizer 时间、peak memory、FSDP world size、packing fill ratio |
| sync | 导出字节数、同步耗时、trainer/rollout version gap |
| end-to-end | iteration wall time、有效样本率、reward、queue depth、idle time |

速率必须明确分母。例如：

```text
model tokens/s       = all tokens seen by learner / learner seconds
trainable tokens/s   = loss_mask==1 tokens / learner seconds
generation tokens/s  = completion tokens / generation seconds
```

它们不能互相替代。Agentic RL 可能 generation tokens/s 很高，却在工具等待；也可能 learner tokens/s 很高，却因为 checkpoint reload 让闭环很慢。

`scripts/throughput_baseline.py` 给出单卡 learner 的真实起点。输出 JSON 可被后续端到端 runner 写进同一份 JSONL。先做三个隔离实验，再做闭环：

1. train-only：固定一批保存的 trajectory，排除 SGLang 和工具。
2. rollout-only：固定策略与工具延迟，排除 learner。
3. end-to-end：才打开异步 rollout、同步间隔和 policy staleness。

每次只改一个旋钮：token budget、global batch、grad accumulation、world size、TP size 或权重同步间隔。每个配置先 warmup，再重复多次，记录中位数和 p95；不要一次扫多个变量。

## 5. 当前推荐执行路径

1. 通读本文件的第 1、2 节，运行 packing contract，能解释每个字段为何存在。
2. 在 5090 运行 FSDP 一步，确认每个 decoder 参数是分片 DTensor，且权重真的改变。
3. 在 4 卡运行 topology group 实验，把 `DP=2 x TP=2` 的 group 成员抄到自己的笔记中。
4. 在独占单卡上跑 throughput baseline，保存 JSON 作为 V9 的第一条基线。
5. 再将固定 trajectory 接入 FSDP train-only。packing 的真正 GPU 路径、权重发布、Megatron TP 依次加入。

在任一步不能回答“这个实验控制了什么变量、失败说明哪条不变量被破坏”，就不要进入下一步。
