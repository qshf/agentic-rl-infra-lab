# 第 3 课：多张 GPU 为什么要分组

## 这课解决什么

一张 GPU 上运行训练代码时，程序只需要处理自己的 Tensor。多张 GPU 训练时，通常会启动多个独立进程：
每个进程控制一张 GPU，并拥有一个编号 `rank`。此时立刻出现一个新问题：**哪些进程需要一起通信？**

通信组（process group）就是“允许且要求一起参加某次通信的一组 rank”。例如一次 `all-reduce` 中，
组内每个 rank 都给出一个数，最后每个 rank 都得到相同的聚合结果。若某个本应参加的 rank 没有参加，
其他 rank 会等待它，程序就可能 hang。

```mermaid
flowchart LR
    R0["rank 0<br/>GPU 0: 贡献 0"] --> OP["同一个 all-reduce"]
    R1["rank 1<br/>GPU 1: 贡献 1"] --> OP
    R2["rank 2<br/>GPU 2: 贡献 2"] --> OP
    OP --> O0["rank 0: 得到 3"]
    OP --> O1["rank 1: 得到 3"]
    OP --> O2["rank 2: 得到 3"]
```

多 GPU 并行没有唯一形式。不同理论选择切开不同东西：有的切训练样本，有的切一个大矩阵，有的切模型
层，有的切长序列，还有的切 MoE expert。本课把这些理论分成五个独立小节；每节都先说明它要解决的
实际问题，再引入缩写和通信。

> 本项目的 [`03_rank_topology.py`](../../scripts/03_rank_topology.py) 是教学用的确定性排列，用来验证
> group 成员和 collective；它**不声称**与 Megatron 内部 rank 编号完全相同。

## 独立理论 1：先复制模型，再分训练数据，数据并行（DP）

**从什么问题出发？** 一张卡已经能放下并计算完整模型，但单卡吞吐不够，希望用更多 GPU 同时训练更多
样本。

做法是让每张卡保存一份相同模型，将一个 batch 分成多份。这个方法称为**数据并行**（Data Parallel,
DP）。它不切模型的任何一层；切的是输入样本。

设有 $D$ 张参与 DP 的卡，对参数 $\theta$，第 $d$ 张卡计算自己的局部梯度 $g_d$。为了让下一步仍是
同一个模型副本，所有卡必须同步平均梯度：

$$
g = \frac{1}{D}\sum_{d=0}^{D-1} g_d,
\qquad
\theta \leftarrow \theta - \eta g.
$$

因此 DP 的通信组由“持有同一份模型副本”的 rank 组成，核心 collective 是梯度 `all-reduce`（或在
FSDP/ZeRO 中采用等价的 `reduce-scatter`）。每个 DP rank 的输入不同，模型逻辑上相同。

```mermaid
sequenceDiagram
    participant D0 as DP rank 0
    participant D1 as DP rank 1
    Note over D0,D1: 同一份模型或同一 TP/FSDP 分片
    D0->>D0: batch 0 前向/反向，得到 g0
    D1->>D1: batch 1 前向/反向，得到 g1
    D0->>D1: all-reduce / reduce-scatter
    D1->>D0: all-reduce / reduce-scatter
    Note over D0,D1: 两者用同一平均梯度更新对应参数
```

**适用**：单卡仍能完成完整模型的计算，希望随 batch 和 GPU 数量扩展吞吐。

**不解决**：单个线性层或 activation 已放不进一张 GPU。此时要引入 TP、PP、CP 或 FSDP。

## 独立理论 2：一层矩阵都太大时，张量并行（TP）

**从什么问题出发？** 即使 batch 很小，一个 Transformer 层里的大矩阵也可能放不进一张 GPU，或单卡
计算该矩阵太慢。此时复制模型已经无济于事，因为复制前提是单卡装得下该层。

做法是让多张卡共同保存并计算**同一个层**的不同矩阵块，称为**张量并行**（Tensor Parallel, TP）。
TP 不是“不同卡各算不同样本”，而是“同一个样本经过同一个层时，多卡合作”。

Tensor Parallelism 将一个大线性层拆给同一 TP group 内的 $T$ 张卡。例如输出维切分时：

$$
W = [W_0, W_1, \ldots, W_{T-1}],
\qquad
Y_i = XW_i,
$$

每张卡只保存并计算自己的 $W_i$。后续算子若需要完整输出，则将各 $Y_i$ 拼接或 all-gather：

$$
Y = [Y_0, Y_1, \ldots, Y_{T-1}].
$$

另一种常见的输入维（row）切分为：

$$
X = [X_0, \ldots, X_{T-1}],
\quad
W = \begin{bmatrix} W_0 \\ \vdots \\ W_{T-1} \end{bmatrix},
\quad
Y = \sum_{i=0}^{T-1} X_iW_i.
$$

这时各 rank 的局部结果必须 `all-reduce` 才能得到 $Y$。Transformer 的 attention 和 MLP 通常交替
使用这两类切分，以减少不必要的完整张量 materialize。

```mermaid
flowchart LR
    X["输入 X"] --> C0["TP rank 0<br/>持有 W0<br/>Y0 = XW0"]
    X --> C1["TP rank 1<br/>持有 W1<br/>Y1 = XW1"]
    C0 --> G["concat / all-gather<br/>或下一算子直接消费分片"]
    C1 --> G
    G --> Y["逻辑完整输出 Y"]
```

**适用**：hidden size、vocab 或单层参数太大，单 GPU 无法容纳或计算效率不足。TP 通信频繁，通常应放在
高带宽低延迟互连域内，例如同一台 NVLink 机器。Megatron 也将 TP 定义为切分 individual layers。

**易混点**：TP 不是 DP。DP 是不同 batch 各算一份完整的逻辑层；TP 是同一个 batch 的同一层由多卡共同
完成。TP 也不同于 FSDP：TP 是模型计算图内的结构化切分，FSDP 主要分片训练状态并在需要时聚集当前单元。

### 先把 DP 和 TP 放到同一台四卡机器

现在只知道 DP 和 TP，也足以理解一套常见的四卡布局：两张卡合作计算一个层（`TP=2`），再复制两份
这样的两卡模型去处理不同样本（`DP=2`）。

| rank | DP 副本编号 | TP 分片编号 | 与谁做 TP 通信 | 与谁做 DP 梯度同步 |
|---:|---:|---:|---|---|
| 0 | 0 | 0 | `[0, 1]` | `[0, 2]` |
| 1 | 0 | 1 | `[0, 1]` | `[1, 3]` |
| 2 | 1 | 0 | `[2, 3]` | `[0, 2]` |
| 3 | 1 | 1 | `[2, 3]` | `[1, 3]` |

```mermaid
flowchart TB
    subgraph replica0[第 0 份模型，处理 batch 0]
        R0[rank 0<br/>层的 TP 分片 0]
        R1[rank 1<br/>层的 TP 分片 1]
        R0 ---|TP：共同计算同一层| R1
    end
    subgraph replica1[第 1 份模型，处理 batch 1]
        R2[rank 2<br/>层的 TP 分片 0]
        R3[rank 3<br/>层的 TP 分片 1]
        R2 ---|TP：共同计算同一层| R3
    end
    R0 ---|DP：同步分片 0 的梯度| R2
    R1 ---|DP：同步分片 1 的梯度| R3
```

DP group 连接的是“同一个 TP 分片位置”的两份副本；TP group 连接的是“同一份模型内部”的不同分片。
这就是为什么两类通信组的成员不同。

## 独立理论 3：模型层数太多时，流水线并行（PP）

**从什么问题出发？** 单个层不一定大，但把数十或数百层都放到一张卡上时，整模型放不下。此时按矩阵
继续切 TP 未必合适；更自然的做法是让不同 GPU 负责不同深度的连续层。

这种沿模型深度切层的方法称为**流水线并行**（Pipeline Parallel, PP）。每张卡称为一个 stage，数据
要依次穿过这些 stage。

Pipeline Parallelism 将连续层划为 $P$ 个 stage：

$$
f(x) = f_{P-1}(\cdots f_1(f_0(x))\cdots).
$$

stage $p$ 只保存自己负责的层。相邻 stage 通过点对点通信发送 activation；反向传播时再反向发送
activation gradient。

```mermaid
sequenceDiagram
    participant S0 as stage 0<br/>Layer 0..7
    participant S1 as stage 1<br/>Layer 8..15
    participant S2 as stage 2<br/>Layer 16..23
    S0->>S0: microbatch 0 forward
    S0->>S1: send activation 0
    S1->>S1: microbatch 0 forward
    S0->>S0: microbatch 1 forward
    S1->>S2: send activation 0
    S2->>S2: microbatch 0 forward / loss
    Note over S0,S2: 微批让不同 stage 同时处理不同 batch，减少空闲 bubble
```

若采用非交错 GPipe 式调度，$M$ 个 microbatch、$P$ 个 pipeline stage 的理想 bubble 比例为：

$$
\text{bubble fraction} \approx \frac{P-1}{M+P-1}.
$$

增大 $M$ 能摊薄 bubble，但会改变梯度累积、activation 存储和调度开销。实践中常用 1F1B 或 virtual
pipeline 来提高利用率，而不是只盲目增加 microbatch。

**适用**：模型很深，按 layer 切分比把 TP 扩展到跨节点更合适。PP 的主要通信是相邻 stage 间的 P2P，
而非全组 all-reduce。

## 独立理论 4：序列太长时，上下文并行（CP）

**从什么问题出发？** 上下文很长时，即使模型权重放得下，随 token 数增长的 activation 和 attention
中间状态也会 OOM。此时问题不在“多少层”或“一个矩阵多大”，而在“一个样本的序列有多长”。

将同一条长序列分给多张卡保存和计算，称为**上下文并行**（Context Parallel, CP）。它切的是 sequence
length 维度，而不是 batch。

Context Parallelism 按 sequence length 切分输入和 activation。设长度为 $S$ 的序列分成 $C$ 块，
第 $c$ 个 rank 持有 $Q_c,K_c,V_c$。对自己的 query，attention 仍依赖整个序列的 key/value：

$$
O_c = \operatorname{softmax}\left(
    \frac{Q_c[K_0;K_1;\ldots;K_{C-1}]^\mathsf{T}}{\sqrt{d_k}}
    + M_c
\right)[V_0;V_1;\ldots;V_{C-1}].
$$

其中 $M_c$ 是正确的因果或 padding mask。也就是说，CP 不能只让每段各自做独立 attention；CP group
必须交换或环传其他段的 K/V，并维持位置和 mask 语义。

```mermaid
flowchart LR
    Q0["CP rank 0<br/>Q0, K0, V0"] --> A0["attention for Q0"]
    KV1["CP rank 1<br/>K1, V1"] -->|交换/环传 KV| A0
    Q1["CP rank 1<br/>Q1, K1, V1"] --> A1["attention for Q1"]
    KV0["CP rank 0<br/>K0, V0"] -->|交换/环传 KV| A1
```

CP 使每张卡保存的序列相关 activation 近似降为原来的 $1/C$，尤其适合长上下文；但它不是“减少
attention 语义”的近似方法。Megatron 的 CP 文档明确区分了 CP 与只切部分 activation 的 sequence
parallelism，并说明 CP 可与 TP、PP、DP 组合。

**适用**：长序列导致 activation OOM，且继续提高 TP 会让层内通信难以隐藏时。

## 独立理论 5：模型是 MoE 时，专家并行（EP）

**从什么问题出发？** MoE（Mixture-of-Experts）层包含很多 expert 子网络，但每个 token 通常只会被
router 选中其中少数几个。若每张卡都保存所有 expert，会浪费大量模型状态。

将不同 expert 放到不同 GPU 的方法称为**专家并行**（Expert Parallel, EP）。它切的是 expert 集合，
而通信对象是“根据 router 选择结果要去往其他 expert 的 token”。

对 MoE 层，router 为 token $x$ 选出 top-$k$ expert 集合 $\mathcal{S}(x)$：

$$
y(x) = \sum_{i \in \mathcal{S}(x)} p_i(x)E_i(x).
$$

Expert Parallelism 将不同的 $E_i$ 放到不同 EP rank。每个 rank 先根据 router 将 token 按目标 expert
重排，通过 `all-to-all` 发给持有目标 expert 的 rank；expert 计算后再 `all-to-all` 把结果送回原 token
位置。

```mermaid
flowchart LR
    TOKENS["本地 token"] --> ROUTER["top-k router"]
    ROUTER --> DISPATCH["按目标 expert 重排"]
    DISPATCH -->|all-to-all| E0["EP rank 0<br/>experts 0..3"]
    DISPATCH -->|all-to-all| E1["EP rank 1<br/>experts 4..7"]
    E0 --> COMBINE["all-to-all 返回并按 token 合并"]
    E1 --> COMBINE
```

EP 只适用于 MoE，不是 dense Transformer 的必需维度。它的瓶颈常是 token 分布不均和 all-to-all 通信；
因此 router 的负载均衡与 expert capacity 是正确性和性能的一部分。将 TP、EP 放在同一高速互连域通常
比跨节点扩张它们更可控。

## 学完五种理论后：它们如何组合

| 维度 | 切分对象 | 核心通信 | 主要缓解的瓶颈 | 是否适用于当前 dense Qwen 实验 |
|---|---|---|---|---|
| DP | batch / 样本 | gradient all-reduce | 吞吐扩展 | 是，FSDP 的 mesh 是 DP 维度 |
| TP | 单层张量 | all-gather、reduce-scatter、all-reduce | 单层参数/计算过大 | 否，本课只学习 group |
| PP | 模型深度 | 相邻 stage P2P | 模型层数/总参数过大 | 否 |
| CP | sequence / activation | K/V 交换或 ring 通信 | 长上下文 activation | 否 |
| EP | MoE experts / token 路由 | token all-to-all | MoE expert 状态与计算 | 否，dense 模型没有 expert |

这些维度可组合，因为它们切分的是不同对象。现在再给每种并行方式一个大小：DP 为 $D$、TP 为 $T$、
PP 为 $P$、CP 为 $C$、EP 为 $E$。在常见的简化计数下，所需 GPU 总数是：

$$
W = D \times T \times P \times C \times E.
$$

一个全局 rank 可以看成五维坐标 $(d,t,p,c,e)$：它既属于某个 DP 副本，也处于某个 TP 分片、PP stage、
CP 序列块和 EP expert 分区。对某一维建 group 时，固定其余四个坐标，只让这一维变化。

```mermaid
flowchart LR
    R["全局 rank"] --> COORD["坐标<br/>(d, t, p, c, e)"]
    COORD --> DP["DP group<br/>仅 d 变化"]
    COORD --> TP["TP group<br/>仅 t 变化"]
    COORD --> PP["PP group<br/>仅 p 变化"]
    COORD --> CP["CP group<br/>仅 c 变化"]
    COORD --> EP["EP group<br/>仅 e 变化"]
```

本项目 `ParallelTopology` 用 `dp, tp, pp, cp, ep` 的顺序枚举这一坐标，因此教学用 rank 排列满足：

$$
r = ((((d \cdot T + t) \cdot P + p) \cdot C + c) \cdot E + e).
$$

### 公式里的大小写分别表示什么？

大写字母表示“这个并行维度有几个位置”，小写字母表示“当前进程处于其中第几个位置”。小写坐标从
`0` 开始计数。

| 大小写 | 含义 | 取值范围 |
|---|---|---|
| `D` / `d` | DP 的模型副本总数 / 当前处于第几个 DP 副本 | `D >= 1`，`0 <= d < D` |
| `T` / `t` | TP 中共同计算一个层的 GPU 数 / 当前是第几个层分片 | `T >= 1`，`0 <= t < T` |
| `P` / `p` | PP 的 pipeline stage 总数 / 当前是第几个 stage | `P >= 1`，`0 <= p < P` |
| `C` / `c` | CP 的序列分片总数 / 当前是第几个序列块 | `C >= 1`，`0 <= c < C` |
| `E` / `e` | EP 的 expert 分区总数 / 当前是第几个 expert 分区 | `E >= 1`，`0 <= e < E` |
| `r` | `torchrun` 分配给当前进程的全局 rank | `0 <= r < D*T*P*C*E` |

这个公式只是把五维坐标压成一个唯一整数，和把五维数组摊平成一维数组相同；它不是训练算法。
例如当前四卡实验设定 `D=2, T=2, P=C=E=1`，总进程数为：

$$
W = 2 \times 2 \times 1 \times 1 \times 1 = 4.
$$

`rank 2` 的坐标是 $(d=1,t=0,p=0,c=0,e=0)$，代入公式：

$$
r = ((((1 \cdot 2 + 0) \cdot 1 + 0) \cdot 1 + 0) \cdot 1 + 0) = 2.
$$

在单机四卡且没有修改 GPU 映射时，通常对应：

```text
rank 0 -> local_rank 0 -> GPU 0
rank 1 -> local_rank 1 -> GPU 1
rank 2 -> local_rank 2 -> GPU 2
rank 3 -> local_rank 3 -> GPU 3
```

因此在这个**单机四卡**例子中，`rank 2` 就是使用 GPU 2 的进程。但严格说 `rank` 是整个训练任务中的
全局进程编号；本机 GPU 编号是 `local_rank`。两者在多机时不相同：两台机器各有四卡时，机器 0 使用
`rank 0..3`，机器 1 使用 `rank 4..7`；机器 1 上的 `rank 6` 对应 `local_rank 2`，即该机器的 GPU 2。

实际生产系统还可能有 FSDP、sequence parallel、expert tensor parallel、distributed optimizer 等
附加维度或复用关系，因此不能只凭这个乘法式推断某个框架的实际 rank 编号。

## Process group 的正确性约束

### 1. 所有 rank 必须按同一顺序创建 group

`dist.new_group()` 不是“只有组内成员才需要知道”的普通函数。对于 NCCL，所有 rank 应以相同顺序创建
所有 group；即使当前 rank 不属于某个 group，也要经过相同的创建序列。否则不同 rank 可能把同一次
内部 communicator 初始化对应到不同成员集合，表现为卡住（hang）或 collective 错配。

项目脚本刻意这样写：

```python
for dimension in DIMENSIONS:
    for members in topology.groups(dimension):
        group = dist.new_group(ranks=members, backend="nccl")
        if rank in members:
            own_groups[dimension] = (members, group)
```
```
own_groups = {
    "dp": ([0, 2], dp_group_handle),
    "tp": ([0, 1], tp_group_handle),
    "pp": ([0], pp_group_handle),
    "cp": ([0], cp_group_handle),
    "ep": ([0], ep_group_handle),
}
```
```python
def groups(self, dimension: str) -> list[list[int]]:
    """返回沿指定维度变化的通信组。

    一个通信组包含在其他所有维度上坐标相同，但在指定维度上坐标不同的所有 ranks。

    例如，对于 dp=2, tp=2 的拓扑（4 个 ranks）：
    - DP 组：[[0, 2], [1, 3]]  # tp 坐标相同的 ranks 组成 DP 组
    - TP 组：[[0, 1], [2, 3]]  # dp 坐标相同的 ranks 组成 TP 组

    Args:
        dimension: 并行维度名称 ('dp', 'tp', 'pp', 'cp', 'ep')

    Returns:
        进程组列表，每个组是一个 rank 列表
    """
    if dimension not in DIMENSIONS:
        raise ValueError(f"未知的维度 {dimension!r}")

    # 使用其他维度的坐标作为桶的键
    buckets: dict[tuple[int, ...], list[int]] = {}
    for rank, coordinate in enumerate(self.coordinates()):
        # 构建键：排除当前维度，保留其他维度的坐标
        key = tuple(value for index, value in enumerate(coordinate) if DIMENSIONS[index] != dimension)
        buckets.setdefault(key, []).append(rank)
    return [buckets[key] for key in sorted(buckets)]
```
```
topology.groups(dimension)

TP groups
buckets = {
    (0, 0, 0, 0): [0, 1],
    (1, 0, 0, 0): [2, 3],
}
DP groups
buckets = {
    (0, 0, 0, 0): [0, 2],
    (1, 0, 0, 0): [1, 3],
}
```
### 2. 同一个 collective 的参与者和调用顺序必须一致

一个 group 内的所有 rank 必须以相同顺序参与同一 collective。例如 `[0, 2]` 组的两端都要调用
`all_reduce`；rank 0 不能先进入该 all-reduce、rank 2 却先进入另一个 group 的 all-reduce。

本实验用 rank 编号作为输入来验证成员集合：

$$
\operatorname{all\_reduce}(r) = \sum_{q \in G} q.
$$

因此 `DP group=[0,2]` 的期望结果是 $0+2=2$，`TP group=[0,1]` 的期望结果是 $0+1=1$。
它不测量训练速度，但能证明 group 成员和 collective 顺序至少一致。

### 3. `DeviceMesh` 是多维 group 的更高层表示

PyTorch 的 `DeviceMesh` 用一个 $n$ 维设备数组表达多维并行，并为各维管理底层 process group。它同样
遵循 SPMD 约束：所有 rank 必须构造相同 mesh；不一致会导致 hang。本课手写 group 是为了让成员关系
可见，后续接入 FSDP/DTensor 时则使用 `DeviceMesh`。

例如有四张 GPU，要实现本课的 `DP=2, TP=2` 布局，可以把 rank 排成一个二维网格：

```text
             TP 维度
           t=0    t=1
dp=0     rank 0  rank 1
dp=1     rank 2  rank 3
```

所有四个进程都运行同一段初始化代码：

```python
import os

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl", device_id=local_rank)

mesh = init_device_mesh(
    device_type="cuda",
    mesh_shape=(2, 2),
    mesh_dim_names=("dp", "tp"),
)

# 每个 rank 取得自己所属的两个 group。
dp_group = mesh["dp"].get_group()
tp_group = mesh["tp"].get_group()
```

`mesh_shape=(2, 2)` 按 rank 顺序表示的网格是：

```python
[
    [0, 1],
    [2, 3],
]
```

因此它自动给出与手写 `topology.groups()` 相同的成员关系：

| 当前 rank | DP group：沿第 0 维变化 | TP group：沿第 1 维变化 |
|---:|---|---|
| 0 | `[0, 2]` | `[0, 1]` |
| 1 | `[1, 3]` | `[0, 1]` |
| 2 | `[0, 2]` | `[2, 3]` |
| 3 | `[1, 3]` | `[2, 3]` |

例如 rank 0 执行：

```python
dist.all_reduce(value, group=dp_group)  # 只与 rank 2 通信
dist.all_reduce(value, group=tp_group)  # 只与 rank 1 通信
```

这里不再需要手动枚举 `[[0, 2], [1, 3]]`、循环调用 `dist.new_group()`，因为 `DeviceMesh` 已按网格
维度管理这些底层 group。区别是：本项目的手写版本方便观察“谁和谁通信”；`DeviceMesh` 更适合让
FSDP、DTensor、Tensor Parallel 等 PyTorch API 使用命名的 mesh 维度。

**SPMD 约束**：四个 rank 必须使用同一个 `mesh_shape=(2, 2)`、相同的维度名称和顺序
`("dp", "tp")`。不能让 rank 0 构造二维 `(2, 2)` mesh、rank 1 构造一维 `(4,)` mesh；两边对
通信组成员的理解不同，初始化或后续 collective 可能一直等待。

当前项目的 FSDP 脚本只需要一维 DP mesh：

```python
mesh = init_device_mesh("cuda", (world_size,), mesh_dim_names=("dp",))
```

例如两卡时它表示 `[rank 0, rank 1]`；FSDP 用这条 DP 维度决定参数如何分片和在哪些 rank 间通信。

## 实验 A：先在 CPU 上看分组

```bash
python3 scripts/03_rank_topology.py --dry-run --dp 2 --tp 2
```

预期重点输出：

```text
world_size=4 = DP=2 * TP=2 * PP=1 * CP=1 * EP=1
TP groups: [[0, 1], [2, 3]]
DP groups: [[0, 2], [1, 3]]
```

先手画出 group，再进入 GPU 实验。若 $D\times T\times P\times C\times E$ 与 `torchrun` 启动的进程数
不相等，脚本会立即报错，而不是在 collective 中等待。

## 实验 B：四张卡实际通信

```bash
torchrun --standalone --nproc_per_node=4 \
  scripts/03_rank_topology.py --dp 2 --tp 2
```

每个 group 做一次 `all_reduce(rank)`。例如 group `[0,2]` 的结果应为 `2`，因为 $0+2=2$。

## 通过标准

```text
PASSED: all conceptual groups were materialized as NCCL collectives.
```

这不是完整 Megatron 训练，但它验证了 Megatron、FSDP 和 DTensor 都依赖的基本事实：每个 rank 进入了
正确的通信组，且同一组内 collective 的参与者一致。

## 速记与延伸阅读

- **DP 切数据，TP 切层，PP 切深度，CP 切上下文，EP 切 expert。** 先问“切的对象是什么”，再问通信。
- **通信组不是标签。** 它规定哪些 rank 必须共同参与同一次 collective。
- **先验证 topology，再接训练。** group 创建顺序或成员错误时，最常见表象是 hang，而不是清晰的 Python 异常。

理论依据：

- [PyTorch `torch.distributed` 与 `DeviceMesh` 文档](https://docs.pytorch.org/docs/stable/distributed.html)：process group、SPMD 和相同 mesh 的约束。
- [PyTorch DeviceMesh 教程](https://docs.pytorch.org/tutorials/recipes/distributed_device_mesh.html)：多维 mesh 如何管理 process group。
- [Megatron Core Parallelism Strategies Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)：DP、TP、PP、CP、EP 的切分目标与组合方式。
- [Megatron Core Context Parallel 文档](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/features/context_parallel.html)：CP 的 attention 通信与 activation 内存动机。
- [Megatron Core `parallel_state` API](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.parallel_state.html)：TP=4、CP=2 时 CP group 的具体 rank 示例。
