# FSDP 原理与超大模型初始化

> 目标：回答两个问题：FSDP 在一个训练 step 内到底做了什么？如果完整模型连一张 GPU 都放不下，
> 参数该怎样初始化和加载？

## 先说结论

FSDP（Fully Sharded Data Parallel）将参数、梯度和 optimizer state 分到多个数据并行 rank。
它使每张 GPU 不必**常驻**完整模型，但在计算某个 FSDP 单元时，仍会暂时收集该单元的完整参数。

所以“模型单卡放不下”的正确解决顺序是：

1. 不要先把完整模型放到某张 GPU，再调用 FSDP。
2. 按 Transformer block 分层分片，使临时收集的范围尽量小。
3. 若完整 checkpoint 放不下任一 CPU 进程，使用 meta 初始化和分布式 checkpoint，让每个 rank
   只 materialize 和读取自己的分片。

FSDP 不是 activation 的替代品。长序列的 activation、单个过大的 Transformer block、临时
all-gather 缓冲区仍然可以造成 OOM。

## 1. DDP 与 FSDP 的差别

设模型有 `P` 字节的参数状态，数据并行有 `N` 个 rank。

```mermaid
flowchart LR
    subgraph DDP[DDP：每张卡完整复制]
        D0[rank 0<br/>参数 P<br/>梯度 P<br/>优化器状态]
        D1[rank 1<br/>参数 P<br/>梯度 P<br/>优化器状态]
    end
    subgraph FSDP[FSDP：长期只保留分片]
        F0[rank 0<br/>参数 P/N<br/>梯度 P/N<br/>优化器状态 P/N]
        F1[rank 1<br/>参数 P/N<br/>梯度 P/N<br/>优化器状态 P/N]
    end
```

DDP 的前提是每张 GPU 都能容纳完整训练状态；FSDP 将这些状态按 rank 分片。代价是每层计算
前后需要通信，因此 FSDP 的首要目标是“模型放得下”，不是保证每一步更快。

## 2. FSDP 一个 step 的参数生命周期

本项目使用 PyTorch FSDP2 的 `fully_shard()`。它将参数原地表示为分片 `DTensor`；forward 和
backward hook 在需要时 all-gather 参数，完成计算后释放完整参数，梯度再 reduce-scatter 回各自
rank。这个过程可概括为：

```mermaid
sequenceDiagram
    participant R0 as rank 0
    participant R1 as rank 1
    participant U as 当前 FSDP 单元

    Note over R0,R1: 稳定状态：每个 rank 只有 U 的参数分片
    R0->>R1: all-gather 各自持有的参数分片
    R1->>R0: all-gather 各自持有的参数分片
    Note over R0,R1: 每个 rank 临时得到完整 U 参数
    R0->>U: forward
    R1->>U: forward
    Note over R0,R1: 若 reshard_after_forward，释放完整 U 参数
    R0->>R1: backward 前再次 all-gather
    R1->>R0: backward 前再次 all-gather
    R0->>U: backward，得到完整梯度
    R1->>U: backward，得到完整梯度
    R0->>R1: reduce-scatter 梯度
    R1->>R0: reduce-scatter 梯度
    Note over R0,R1: 每个 rank 用自己的参数/梯度/optimizer 分片更新
```

实际峰值显存不是简单的 `P / N`，而近似包括：

```text
本 rank 的参数、梯度、optimizer 分片
+ 当前 FSDP 单元的临时完整参数
+ 当前层 activation
+ 通信和 CUDA 临时缓冲区
```

因此应当将每个 Transformer block 作为 FSDP 单元，而不是只对整个根模型调用一次 FSDP。前者
限制了任意时刻 all-gather 的参数规模，也更容易重叠通信与计算。

### 两张卡计算一个线性层的例子

下图按“4 层模型、2 张 GPU、每层分片为 `w0/w1`”展开完整的一步训练。它将前向与反向阶段中
“临时拥有完整层参数”和“长期只拥有本地参数分片”分开画出：

![两张 GPU 上 FSDP 的完整训练步骤](assets/fsdp-two-gpu-full-training-step.png)

假设线性层权重为 $W \in \mathbb{R}^{d_{out} \times d_{in}}$，FSDP world size 为 $2$。
为便于说明，按第 0 维将权重分为 $W_0$ 和 $W_1$；FSDP2 的 `DTensor` 也是沿第 0 维表示
参数分片。rank 0 和 rank 1 分别处理不同的输入 batch $X_0$、$X_1$。

```mermaid
flowchart TB
    subgraph S[稳定状态：只保存本地分片]
        W0[rank 0: W0]
        W1[rank 1: W1]
        X0[rank 0: 本地 batch X0]
        X1[rank 1: 本地 batch X1]
    end

    W0 --> AG[all-gather 当前 FSDP 单元]
    W1 --> AG
    AG --> F0[rank 0: 临时完整 W]
    AG --> F1[rank 1: 临时完整 W]

    X0 --> M0[rank 0: Y0 = X0 W^T]
    F0 --> M0
    X1 --> M1[rank 1: Y1 = X1 W^T]
    F1 --> M1

    M0 --> G0[rank 0: 本地梯度贡献]
    M1 --> G1[rank 1: 本地梯度贡献]
    G0 --> RS[reduce-scatter]
    G1 --> RS
    RS --> U0[rank 0: 保留 dW0 并更新 W0]
    RS --> U1[rank 1: 保留 dW1 并更新 W1]
```

上图把一个层压缩成一个方块。下面按你的 `Layer0` 到 `Layer3`、两张卡、每层两份权重
`[w0, w1]` 展开完整过程。这里卡 1 长期保存每层的 `w0`，卡 2 长期保存每层的 `w1`；
`w1` 从未离开卡 2，前向或反向结束时释放的只是卡 1 上临时 all-gather 得到的 `w1` 副本，反之亦然。

```mermaid
sequenceDiagram
    participant C1 as 卡 1（常驻每层 w0）
    participant C2 as 卡 2（常驻每层 w1）

    Note over C1,C2: 稳定状态：卡 1={L0:w0,L1:w0,L2:w0,L3:w0}；卡 2={L0:w1,L1:w1,L2:w1,L3:w1}

    rect rgb(232, 245, 253)
        Note over C1,C2: 前向：卡 1 处理 X1，卡 2 处理 X2；两卡运行相同层序列
        loop Layer0 -> Layer1 -> Layer2 -> Layer3
            C1->>C2: all-gather 当前层分片
            C2->>C1: all-gather 当前层分片
            Note over C1,C2: 两卡都临时拥有当前层完整 W=[w0,w1]
            C1->>C1: H1(k+1)=Layerk(H1(k), W)
            C2->>C2: H2(k+1)=Layerk(H2(k), W)
            C1->>C1: 保存本地 activation；释放临时完整 W
            C2->>C2: 保存本地 activation；释放临时完整 W
        end
        C1->>C1: 计算本地 loss1
        C2->>C2: 计算本地 loss2
    end

    rect rgb(255, 243, 224)
        Note over C1,C2: 反向：Layer3 -> Layer2 -> Layer1 -> Layer0
        loop 当前层 Layerk，k 从 3 递减到 0
            C1->>C2: 再次 all-gather 当前层分片
            C2->>C1: 再次 all-gather 当前层分片
            Note over C1,C2: 两卡都临时拥有完整 W=[w0,w1]
            C1->>C1: 用本地 activation 和 loss1 算 g1(w0), g1(w1)
            C2->>C2: 用本地 activation 和 loss2 算 g2(w0), g2(w1)
            C1->>C2: reduce-scatter 梯度
            C2->>C1: reduce-scatter 梯度
            Note over C1,C2: 卡 1 得到平均后的 dw0；卡 2 得到平均后的 dw1
            C1->>C1: 释放当前层完整 W 和已消费 activation
            C2->>C2: 释放当前层完整 W 和已消费 activation
        end
    end

    C1->>C1: optimizer.step()：只更新 L0..L3 的 w0
    C2->>C2: optimizer.step()：只更新 L0..L3 的 w1
    Note over C1,C2: 回到稳定分片状态，进入下一批数据
```

前向计算时，两张卡都暂时拥有完整的 $W$，但输入不同：

$$
Y_0 = X_0 W^\mathsf{T}, \qquad
Y_1 = X_1 W^\mathsf{T}
$$

设各 rank 的局部损失为 $\mathcal{L}_0$、$\mathcal{L}_1$，全局目标取平均：

$$
\mathcal{L} = \frac{1}{2}\left(\mathcal{L}_0 + \mathcal{L}_1\right), \qquad
G = \nabla_W \mathcal{L}
$$

backward 后，`reduce-scatter` 把聚合后的完整梯度 $G$ 切回分片：

$$
G = \begin{bmatrix}G_0 \\ G_1\end{bmatrix}, \qquad
\text{rank 0 保留 } G_0, \quad \text{rank 1 保留 } G_1
$$

每个 rank 只用自己的参数分片、梯度分片和 optimizer state 分片更新：

$$
W_i \leftarrow \operatorname{AdamW}(W_i, G_i, \text{state}_i), \qquad i \in \{0, 1\}
$$

这解释了一个常见误解：FSDP 并不把单次 $XW^\mathsf{T}$ 矩阵乘法切成两张卡共同完成。它先
all-gather 当前层，再让每张卡用**不同 batch**独立执行完整层计算，因此本质仍是数据并行。
将一次矩阵乘法本身拆到多张卡的是 Tensor Parallel（TP）。

可配合阅读：

- [PyTorch 官方 FSDP 原理博客](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/)：介绍嵌套 FSDP 单元与 all-gather/reduce-scatter。
- [PyTorch 2.4 发布博客](https://pytorch.org/blog/pytorch2-4/)：介绍 FSDP2 以逐参数 `DTensor` 分片替代 FSDP1 的 flat parameter 设计。

## 3. FSDP2 的最小包装骨架

以下代码是对本项目 [`_wrap_fsdp()`](../../scripts/02_fsdp_one_step.py) 的抽象。重点是**从内到外**先
分片 block，再分片根模型；optimizer 必须在分片之后创建，因为参数已变为 `DTensor`。

```python
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)

for block in model.layers:       # 先处理每个 Transformer block
    fully_shard(block, mesh=mesh, mp_policy=policy)
fully_shard(model, mesh=mesh, mp_policy=policy)  # 再处理 embedding、lm head 等剩余参数

optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
```

运行 forward 时必须调用 `model(inputs)`，不要绕过模块调用 hook 直接调用未经注册的
`model.forward(inputs)`。FSDP2 的 all-gather hook 由模块调用触发。

参考代码与 API：

- [PyTorch FSDP2 `fully_shard` 文档与示例](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)
- [PyTorch 官方 FSDP 原理博客](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/)

## 4. 最容易误解的问题：初始化时完整模型放在哪里？

训练期的参数已分片，不代表初始化期没有完整副本。下面三条路径的差异决定了模型能否真正扩展。

```mermaid
flowchart TD
    A[单文件或 HF 全量 checkpoint] --> B{加载策略}
    B --> C[每个 rank 全量 CPU 加载]
    B --> D[仅 rank 0 全量 CPU 加载]
    B --> E[meta 骨架 + 分布式分片 checkpoint]
    C --> C1[简单，但每个 CPU 进程都需容纳完整模型]
    D --> D1[GPU 可避免完整副本，但 rank 0 CPU 仍需容纳完整模型]
    E --> E1[每个 rank 只恢复自己的分片<br/>适合超大训练恢复]
```

### 4.1 当前项目：CPU 全量引导

[`scripts/02_fsdp_one_step.py`](../../scripts/02_fsdp_one_step.py) 为了教学直接：每个 rank 通过
`AutoModelForCausalLM.from_pretrained()` 在 CPU 构建完整 Qwen，保存完整 `state_dict`，再调用
`fully_shard()`，最后由 rank 0 广播状态。

这条路径对 0.6B 实验足够清楚，也避免了“每张 GPU 先长期放完整模型”的错误。但它不适合超大
模型：每个 rank 的 CPU 仍要容纳完整 checkpoint，rank 0 在将状态写入 GPU 的阶段也会有较高峰值。
因此它是 FSDP 正确性实验，不是生产级大模型加载器。

### 4.2 meta 初始化：只创建模型骨架

`meta` device 上的 tensor 只有 shape、dtype 等元数据，没有参数数据。它让程序先建立网络结构、
选择分片边界，再按需填入权重，而不是在构造模型时就分配数十 GB 的 CPU 或 GPU 存储。

Hugging Face Accelerate 的下列代码是理解该机制的最小参考。它用于大模型**推理**的加载和分发，
不是直接可替换的 FSDP 训练器：

```python
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM

config = AutoConfig.from_pretrained(model_name)
with init_empty_weights():
    model = AutoModelForCausalLM.from_config(config)  # 参数位于 meta，没有真实权重
```

之后必须使用能按目标设备或分片写入真实权重的加载器。meta 模型不能直接 `.to("cuda")`，也不能
把它误认为已经完成 `from_pretrained()`。参考：

- [Hugging Face Accelerate：处理大模型推理](https://huggingface.co/docs/accelerate/usage_guides/big_modeling)
- [PyTorch meta device 文档](https://docs.pytorch.org/docs/stable/meta.html)

### 4.3 分布式 checkpoint：训练恢复的可扩展路径

对于训练，最终目标不是“rank 0 读完整 checkpoint 再广播”，而是 checkpoint 本身就是可分片的：
每个 rank 读取并恢复自己负责的模型和 optimizer state。这样 GPU 和 CPU 都不需要出现完整模型副本。

下面是概念骨架；真实实现应沿用 PyTorch Distributed Checkpoint（DCP）教程中的 FSDP2 保存、加载
顺序和 state dict 配置：

```python
import torch.distributed.checkpoint as dcp

# model 已完成 fully_shard()；optimizer 已从分片参数创建。
state = {"model": model, "optimizer": optimizer}
dcp.load(state_dict=state, checkpoint_id=checkpoint_dir)
```

首次从 Hugging Face 全量权重迁移时，仍可能需要一台 CPU 内存足够的机器完成一次转换；转换后的
分片 checkpoint 才能在后续恢复时避免单进程全量加载。

参考代码：

- [PyTorch Distributed Checkpoint + FSDP2 教程](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)
- [PyTorch FSDP state-dict 与 rank 0 加载示例（FSDP1 API）](https://docs.pytorch.org/docs/stable/fsdp.html)

## 5. 选择方案的决策表

| 条件 | 建议方案 | 不要做什么 |
|---|---|---|
| 0.6B 到数 B，主机内存充足 | CPU 全量加载后 FSDP 分片；用于功能验证 | 在每张 GPU 先 `model.to("cuda")` 再包 FSDP。 |
| 单卡 GPU 放不下，但 rank 0 CPU 放得下 | rank 0 CPU 加载、广播分片 | 每个 rank 都重复读取全量 checkpoint。 |
| 任一 CPU 进程也放不下完整 checkpoint | meta 初始化 + 分布式分片 checkpoint | 把 `device_map="auto"` 的推理加载直接当成分布式训练。 |
| 单个 block 或 activation 仍 OOM | 更细 FSDP 单元、activation checkpointing、缩短序列或增加 GPU | 只增加 FSDP world size 而不检查峰值来源。 |

## 6. 实施前检查清单

1. 先用 `nvidia-smi` 确认目标 GPU 有足够空闲显存；容器可见 GPU 不等于显存可用。
2. 使用与 rank 数一致的 `torchrun --nproc_per_node` 和 FSDP device mesh。
3. 确认每个 rank 的本地参数量小于完整参数量。
4. 完成一次 forward、backward 和 `optimizer.step()`；仅成功初始化通信组不算通过。
5. 保存训练恢复 checkpoint 时优先使用分片格式，避免未来恢复时重新引入 rank 0 或 CPU 全量瓶颈。

## 延伸阅读

- [PyTorch：Introducing Fully Sharded Data Parallel API](https://pytorch.org/blog/introducing-pytorch-fully-sharded-data-parallel-api/)，FSDP 的动机、嵌套分片和通信流程。
- [PyTorch：FSDP2 `fully_shard`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)，本项目使用的 API、`DTensor` 与 hook 语义。
- [PyTorch：Distributed Checkpoint Recipe](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)，FSDP2 分布式保存与恢复的可运行参考。
- [Hugging Face Accelerate：Big Model Inference](https://huggingface.co/docs/accelerate/usage_guides/big_modeling)，meta 空权重初始化的参考实现；注意该页讨论的是推理加载。
