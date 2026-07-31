# 第 2 课：显存不足时，FSDP 做了什么

## 这课解决什么

训练显存主要来自三类东西：

| 类别 | 直觉 |
|---|---|
| 参数 | 模型本身的权重 |
| optimizer state | Adam 为每个参数保存的历史量 |
| activation | 模型前向计算中产生的中间结果，例如每层的 hidden states |

长 trajectory 常使 activation 变大；大模型常使参数和 optimizer state 变大。先区分这两类，
才能决定该用 FSDP、activation checkpointing，还是减少 token budget。

## FSDP 的一句话解释

先展开本节会用到的缩写：

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| GPU | Graphics Processing Unit | 图形处理器；这里指用于模型训练的计算卡。 |
| DDP | Distributed Data Parallel | 分布式数据并行；每张 GPU 都保存完整模型副本，各卡处理不同数据后同步梯度。 |
| FSDP | Fully Sharded Data Parallel | 全分片数据并行；将参数、梯度和 optimizer state 分片保存到多张 GPU。 |
| NCCL | NVIDIA Collective Communications Library | NVIDIA 的集合通信库，负责多张 GPU 之间的 all-reduce、all-gather 等通信。 |
| AdamW | Adaptive Moment Estimation with decoupled Weight Decay | 带解耦权重衰减的 Adam 优化器。 |

普通数据并行中，每张卡都保存完整模型。FSDP 把参数、梯度和 optimizer state 分到多张卡上。
需要计算某一层时，卡之间临时凑齐这层参数；算完再把结果分回去。

```text
DDP:  GPU0 有完整模型，GPU1 也有完整模型
FSDP: GPU0 和 GPU1 各有模型的一部分
```

FSDP 的首要收益是“模型放得下”，不是保证 step 更快。

## 一次训练 step 中发生了什么

设模型参数总量为 `P`，有 `N` 张 GPU。FSDP 的稳定存储状态下，每个 rank 只长期保存大约
`P / N` 的参数分片、梯度分片和 optimizer state 分片；但计算某一层时，仍必须临时拿到该层
的完整参数。因此 FSDP 降低的是**常驻**模型状态，不会让计算完全不需要完整层。

```text
初始化：     完整参数 -> 按 rank 切分为参数分片（DTensor）
forward 前： 当前 FSDP 单元的参数分片 --all-gather--> 完整层参数
forward 后： 释放该单元的完整层参数，恢复为参数分片
backward 前： 再次 all-gather 当前单元的完整层参数
backward 后： 完整梯度 --reduce-scatter--> 各 rank 的梯度分片
optimizer：  每个 rank 只更新自己拥有的参数分片及 optimizer state 分片
```

这里的 FSDP 单元通常是一层 Transformer block，而不是整个模型。逐层调用 `fully_shard()`，
最后再调用根模型，能让 all-gather 的粒度保持在单层附近；若只给整个根模型调用一次，某一时刻
需要凑齐的参数会更大，峰值显存也更高。`scripts/02_fsdp_one_step.py` 的 `_wrap_fsdp()` 正是先处理
decoder layer、再处理根模型。

因此，单卡峰值显存仍近似包含：本 rank 的分片状态 + 当前完整 FSDP 单元 + activation +
临时通信缓冲区。若单个 block 本身过大，或序列很长导致 activation 很大，FSDP 仍可能 OOM；
此时需要更细的分片粒度、activation checkpointing、更多 GPU 或更小的 batch/sequence。

## 大模型初始化：分片不等于不需要完整模型

“训练时参数被分片”与“模型初始化时任何设备都不必放下完整模型”是两件事。许多初学实现会先
按普通方式加载预训练模型、再调用 FSDP；如果模型已经无法放进单张 GPU，FSDP 来得太晚。

本项目的 `02_fsdp_one_step.py` 使用的是**CPU 全量引导**，流程如下：

```text
每个 rank 在 CPU 上加载完整 Qwen 权重
-> 保存完整 state dict
-> 用 fully_shard() 将模型参数变为分片 DTensor
-> rank 0 将状态写入 GPU 并广播分片
-> 各 rank 只保留自己的 GPU 分片
```

它适合 0.6B 的教学实验：避免每张 GPU 在训练开始前都长期保留完整权重，也能演示 rank 0
广播。但它**不能**解决任一进程的 CPU 内存放不下完整 checkpoint 的问题，而且 rank 0 在加载
阶段仍可能出现较高的 GPU 峰值。因此不能把这个脚本直接当作几十 B 级模型的加载方案。

真正的大模型常用以下三种路径：

| 路径 | 是否需要某个 GPU 放下完整模型 | 是否需要某个 CPU 进程放下完整 checkpoint | 适用场景 |
|---|---|---|---|
| rank 0 全量加载后广播 | 否，若先在 CPU 加载再分片 | 是 | 模型能放进主机内存，优先追求实现简单。 |
| meta 初始化后分片加载 | 否 | 取决于 checkpoint 加载器；正确实现可避免 | 模型对象结构很大，需先建立“空壳”再填充分片。 |
| 分布式 checkpoint | 否 | 否 | 超大模型的训练恢复和长期生产训练。 |

### 1. meta 初始化：先创建模型骨架，不分配权重存储

PyTorch 的 `meta` device 只保存 tensor 的形状、dtype 等元数据，不保存真实数值。先在 `meta`
上构建模型并完成 FSDP 包装后，再让每个 rank 只 materialize 自己负责的参数分片，就不会因为
构造模型而在任一 GPU 分配完整参数。Transformers 场景中通常通过其空权重初始化能力完成这一步。

注意：meta tensor 没有真实数据，不能直接当作已加载的模型训练。必须配合一个能把 checkpoint
权重按分片写入参数的加载流程；不能对 meta 模型直接调用普通 `load_state_dict()` 后就假设它已
经被正确 materialize。

### 2. 分片 checkpoint：每个 rank 只读取自己的那一份

最可扩展的方案是将 checkpoint 保存为分布式分片格式。恢复时，rank 0、rank 1 等进程各自从
存储读取并恢复自己负责的参数、优化器状态分片，不需要先在任何一个 rank 聚合完整 `state_dict`。
PyTorch Distributed Checkpoint 就是为这类读取和保存路径准备的。

首次把一个 Hugging Face 的全量 checkpoint 转换为分片 checkpoint 时，仍可能需要一台 CPU 内存
足够的机器执行一次转换；之后的训练恢复就不再有“单进程必须装下完整模型”的要求。

### 3. 初始化时还要避免什么

- optimizer 必须在 `fully_shard()` 之后创建，因为 FSDP 已把普通参数替换为分片 `DTensor`。
- 权重共享（例如 embedding 与 lm head）必须在分片和加载流程中保持同一份参数关系，不能被重复
  materialize。
- 加载完成后应验证每个 rank 的本地参数量小于完整参数量，并实际执行一次 forward/backward/step。
  仅看到模型成功构造或通信组初始化，并不能证明分片训练可用。

PyTorch FSDP2 的 `fully_shard()` 在初始化时将参数转换为按 device mesh 分片的 `DTensor`，并在
forward/backward 的前后执行 all-gather、释放和 reduce-scatter。官方文档：
[FSDP2 `fully_shard`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)、
[meta device](https://docs.pytorch.org/docs/stable/meta.html)、
[Distributed Checkpoint](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)。

## 实验：两张卡完成真实 Qwen 一步训练

先在 Docker **宿主机**确认模型目录；本机的 Qwen 目录是
`/home/ubuntu/models/Qwen/Qwen3-0.6B`。启动脚本会将它以只读方式挂载到容器内的
`/models/Qwen3-0.6B`。

FSDP 需要两张有足够空闲显存的 GPU。`GPU_IDS=0,1` 表示将物理卡 0 和 1 映射为容器内的
`cuda:0` 和 `cuda:1`。容器可见 GPU 并不代表显存可用；当前 `vllm-qwen36-27b` 占用四张卡
各约 28.9 GiB 时，必须先停止该服务，或改用真正空闲的两张卡。

首次启动或需要更新已有容器的挂载时，在宿主机执行：

```bash
cd /home/ubuntu/agentic-rl-infra-lab
docker rm -f agentic-rl-te-cudnn-lab 2>/dev/null || true
GPU_IDS=0,1 bash docker/start_te_cudnn_system_lab.sh \
  /home/ubuntu/models/Qwen/Qwen3-0.6B
```

确认模型和目标 GPU 已映射后，在容器内运行：

```bash
docker exec agentic-rl-te-cudnn-lab bash -lc '
  test -f /models/Qwen3-0.6B/config.json
  cd /workspace/agentic-rl-infra-lab
  torchrun --standalone --nproc_per_node=2 \
    scripts/02_fsdp_one_step.py --model-path /models/Qwen3-0.6B
'
```

若容器由其他方式启动，也必须把宿主机模型目录挂载到容器内，并将对应的容器路径传给
`--model-path`。

若服务器可访问 Hugging Face，也可直接传仓库名，让 Transformers 下载模型：

```bash
torchrun --standalone --nproc_per_node=2 \
  scripts/02_fsdp_one_step.py --model-path Qwen/Qwen3-0.6B
```

例如，把宿主机路径 `/home/ubuntu/models/Qwen/Qwen3-0.6B` 直接传给未挂载模型的容器时，
Transformers 会把它当作仓库名，随后报 `Repo id must be in the form ...`。这表示模型路径
错误，不是 NCCL、FSDP 或两张 GPU 的错误。

## 通过标准

日志末尾应包含：

```text
PASSED: FSDP2 real-model update
```

它表示：NCCL 能通信、Qwen 完成 forward/backward、梯度可用、AdamW 的确改变了权重，而且
每个 rank 只保留参数分片。这里的 rank 是分布式进程编号；本实验有两张 GPU，因此会有
rank 0 和 rank 1 两个训练进程。

## 本课刻意不做什么

- 不做 packing。
- 不做 rollout。
- 不测速度。

这样失败时能明确判断是 FSDP 环境、模型路径、NCCL，还是 loss 出错，而不是把问题混在一起。
