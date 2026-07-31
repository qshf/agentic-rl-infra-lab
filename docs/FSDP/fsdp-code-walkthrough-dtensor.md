# FSDP 代码走读：rank、DTensor 与参数分片

> 本文对应 [`scripts/02_fsdp_one_step.py`](../../scripts/02_fsdp_one_step.py) 的模型加载与单步验证代码。
> 主问题：4 个训练进程如何从一个完整 checkpoint 得到各自的 GPU 参数分片，以及代码如何验证分片参数被更新？

相关背景见 [FSDP 原理与超大模型初始化](fsdp-principles-large-model-initialization.md) 和
[FSDP / 大模型初始化加载：方案与优缺点](fsdp-model-loading-slime-vs-lab.md)。

## 问题链

### 问题 1：rank、进程、GPU 和 CPU 分别是什么关系？

**思路**：`torchrun` 启动多个独立进程。每个进程有一个全局编号 `rank`，并通过 `LOCAL_RANK`
选择一张本机 GPU。

```python
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
rank = dist.get_rank()
```

在单机四卡时，通常是：

| 进程 | `rank` | `local_rank` | 使用的 GPU |
|---|---:|---:|---|
| 进程 0 | 0 | 0 | GPU 0 |
| 进程 1 | 1 | 1 | GPU 1 |
| 进程 2 | 2 | 2 | GPU 2 |
| 进程 3 | 3 | 3 | GPU 3 |

**结论**：GPU 各自有独立显存；同一台机器上的进程共享机器的物理 CPU 和 RAM，但每个进程有
独立虚拟地址空间。多机训练时，每台机器各有自己的 CPU、RAM 和 GPU，CPU 内存不跨机器共享。

### 问题 2：rank 0 在模型加载时走哪个分支？

```python
use_meta = not config.tie_word_embeddings
build_skeleton_on_meta = use_meta and rank != 0

if build_skeleton_on_meta:
    # 非 rank 0：只建立 meta 骨架
    ...
else:
    # rank 0，或兼容性回退时的所有 rank：从磁盘加载完整 CPU 权重
    model = AutoModelForCausalLM.from_pretrained(...)
```

`rank == 0` 时，`rank != 0` 恒为 `False`，因此 `build_skeleton_on_meta` 恒为 `False`。
rank 0 一定走 `else`，从磁盘在 **CPU** 上加载完整权重。

| 模型配置 | rank 0 | rank 1 至 rank 3 |
|---|---|---|
| `tie_word_embeddings=False` | CPU 加载完整权重 | meta device 上只建骨架 |
| `tie_word_embeddings=True` | CPU 加载完整权重 | CPU 加载完整权重（回退方案） |

**结论**：正常的 meta 路径中，完整 checkpoint 在整个集群 CPU 内存里只存在 rank 0 的一份。

### 问题 3：`tie_word_embeddings=True`、meta device 和 hang 是什么？

`tie_word_embeddings=True` 意味着输入 token embedding 和输出 `lm_head` 共享同一份参数，概念上类似：

```python
model.get_input_embeddings().weight is model.lm_head.weight
```

meta device 上的 Tensor 只有形状、dtype 等元数据，不分配真实 CPU/GPU 存储。代码用它让非 0 rank
先建立模型结构，而不读完整 checkpoint：

```python
with init_empty_weights():
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
```

共享参数和 meta 初始化的组合在相关依赖版本中可能让分布式初始化或同步无法继续，即 **hang**：进程还在，
但没有报错、日志也不再推进，其他 rank 因等待该 rank 而一起卡住。因此代码对共享 embedding 的模型
禁用 meta 初始化，退回所有 rank 在 CPU 完整加载的兼容路径。

**结论**：这个回退牺牲 CPU 内存以换取稳定性；它不代表训练期 FSDP 参数不再分片。

### 问题 4：完整 CPU 权重如何变成各 GPU 的分片？

加载后，关键顺序是：

```python
full_state = model.state_dict()     # rank 0：完整权重仍在 CPU
model = _wrap_fsdp(model, mesh)     # 参数成为按 mesh 分布的 DTensor
model = model.to_empty(device=local_rank)
set_model_state_dict(
    model,
    full_state,
    options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True),
)
```

| 步骤 | rank 0 | 其他 rank |
|---|---|---|
| `full_state = model.state_dict()` | 获得真实完整 CPU 权重 | meta 路径下只是占位状态 |
| `_wrap_fsdp()` | 定义参数的分片布局 | 定义相同的分片布局 |
| `to_empty(cuda)` | 仅为本 rank 分片分配未初始化 GPU 存储 | 相同 |
| `set_model_state_dict(...)` | 按布局提供并发出权重 | 接收并写入本地分片 |

`full_state_dict=True` 表示输入是未分片的完整 state dict；`broadcast_from_rank0=True` 表示 rank 0
是数据来源。所有 rank 都必须参与这个集体调用，但非 0 rank 的 `full_state` 不参与加载。

以四卡、一个权重 `w0` 为例，若完整权重可表示为：

```text
rank 0 CPU: w0 = [w_01, w_02, w_03, w_04]
```

那么 `set_model_state_dict()` 会按 FSDP 布局将其写入：

```text
rank 0 GPU: w_01
rank 1 GPU: w_02
rank 2 GPU: w_03
rank 3 GPU: w_04
```

这不是 rank 0 把完整 `w0` 复制四份到四张 GPU；rank 0 的 CPU `full_state` 是数据来源，通信和
写入按分片布局完成，最终每张 GPU 仅保留属于自己的分片。

**结论**：`to_empty()` 不会把 rank 0 的完整模型搬进 GPU。完成加载后，每张 GPU 常驻的只是本 rank 的
参数分片。

### 问题 5：参数和 buffer 为什么分开同步？

```python
set_model_state_dict(...)  # 填充 FSDP 参数分片

for _name, buffer in model.named_buffers():
    dist.broadcast(buffer, src=0)
```

参数（parameter）会求梯度并由 optimizer 更新，例如 `Linear.weight`。buffer 是注册到模型、但不由
optimizer 更新的状态，例如 BatchNorm 的运行统计量、mask 或缓存。

`dist.broadcast(buffer, src=0)` 让 rank 0 的每个 buffer 覆盖其他 rank 的对应 buffer，以确保所有
rank 一致。buffer 不作为 FSDP 参数分片来管理，显式广播也是对状态同步的兜底。

**结论**：参数的目标是“每个 rank 持有不同分片”；buffer 的目标是“每个 rank 持有相同值”。

## 四卡 DTensor 例子

假设模型有四层：`Layer0`、`Layer1`、`Layer2`、`Layer3`；每层有两个权重 `w0`、`w1`。对每个权重，
FSDP 将其沿某一维划分为四个分片：

```text
Layer0.w0 = [w_01, w_02, w_03, w_04]
```

在稳定状态下：

| rank / GPU | `Layer0.w0` 的本地存储 |
|---|---|
| rank 0 / GPU 0 | `w_01` |
| rank 1 / GPU 1 | `w_02` |
| rank 2 / GPU 2 | `w_03` |
| rank 3 / GPU 3 | `w_04` |

每个 rank 中的 `Layer0.w0` 都是一个 `DTensor`。它逻辑上代表完整 `w0`，但实际数据只保存当前
rank 的那一片，另有元数据描述完整形状、device mesh 和分片规则。

```python
sharded_parameter = _find_sharded_parameter(model, DTensor)
```

该函数等价于：

```python
next(parameter for parameter in model.parameters() if isinstance(parameter, DTensor))
```

它选取参数遍历顺序中第一个 `DTensor`，通常是某个 block 中的一个权重张量，**不是整个 block**。
所有 rank 按相同模型结构和相同遍历顺序，选到的是同一个逻辑参数，例如 `Layer0.w0`；各自持有的
只是不同本地分片。

| 表达式 | rank 0 的值 | rank 1 的值 | 是否通信 |
|---|---|---|---|
| `sharded_parameter.to_local()` | `w_01` | `w_02` | 否 |
| `sharded_parameter.to_local().numel()` | `len(w_01)` | `len(w_02)` | 否 |
| `sharded_parameter.numel()` | `len(w0)` | `len(w0)` | 否，只读元数据 |
| `sharded_parameter.full_tensor()` | 完整 `w0` | 完整 `w0` | 是，all-gather |

因此：

```python
local_numel = sharded_parameter.to_local().numel()
full_numel = sharded_parameter.numel()
assert local_numel < full_numel
```

是在检查“当前参数真的被分片”。四等分且没有填充时，`local_numel` 约为 `full_numel / 4`。

## `full_tensor()`、`detach()` 与更新验证

单步实验不以 `full_tensor()` 训练模型，只用它验证一个参数发生了更新：

```python
before = sharded_parameter.full_tensor().detach().clone()
# forward -> backward -> optimizer.step()
after = sharded_parameter.full_tensor().detach().clone()

assert (after - before).norm() > 0
```

### `full_tensor()` 放在哪里？

它会让参与调用的 rank 通信聚合分片；在这个四卡例子中，每张调用它的 GPU 都会临时得到：

```text
w0 = [w_01, w_02, w_03, w_04]
```

默认结果在 GPU 显存，不会自动进入 CPU RAM。要移到 CPU，必须显式调用 `.cpu()`。
这是集体通信操作，参与的 rank 应以一致的顺序调用，否则可能相互等待而 hang。由于这里只聚合一个参数
用于断言，额外显存通常可接受；不要在训练主路径中对全部参数逐个调用它。

### `detach().clone()` 分别做什么？

| 调用 | 作用 |
|---|---|
| `detach()` | 脱离 autograd 计算图，不为这个检查快照追踪梯度，也不保留反向传播关系。 |
| `clone()` | 复制底层数据，获得独立快照，之后 `optimizer.step()` 修改参数时不会改变 `before`。 |

**结论**：`before`、`after` 是用于断言的完整 GPU 参数快照，不是模型训练时常驻的完整模型副本。

## 易混点对比表

| 容易混淆的说法 | 正确理解 |
|---|---|
| “rank 0 把完整模型放到 GPU，再切分。” | 不对。此代码先 `to_empty()`，每个 rank 只为自身分片分配 GPU 存储；完整权重在 rank 0 CPU 的 `full_state` 中作为加载来源。 |
| “每个 GPU 有自己的 CPU。” | 不对。GPU 有独立显存；同机 GPU 共享机器 CPU/RAM。进程的地址空间仍彼此隔离。 |
| “第一个 `DTensor` 是第一个 Transformer block。” | 不一定。它是参数遍历中的第一个分片参数张量，可能是 block 内某个 `weight`。 |
| “`full_tensor()` 只在 rank 0 聚合。” | 不对。哪个 rank 调用，哪个 rank 都会临时得到完整 Tensor；它需要各 rank 协作通信。 |
| “FSDP 永远没有完整权重。” | 不准确。稳定状态只有分片；计算当前 FSDP 单元或显式 `full_tensor()` 时，完整的**当前参数/单元**会暂时出现在 GPU。 |
| “共享 embedding 时不分片。” | 不对。这里只是不走 meta 骨架加载；后续仍可由 FSDP 分片训练。 |

## 核心洞见

这段代码把“初始化时完整权重在哪里”与“训练时参数常驻在哪里”分开处理：rank 0 在 CPU 保存一次完整
checkpoint 作为来源，FSDP 将其分发为各 GPU 的 `DTensor` 分片。训练验证选一个分片参数、临时聚合为
完整 Tensor 做更新前后比较，从而证明分片布局和 optimizer 更新都真实生效。

## 上接 / 下启

- 上接：先理解 [_wrap_fsdp()](../../scripts/02_fsdp_one_step.py) 为什么按 block 从内到外调用 `fully_shard()`，以及一次 forward/backward 的 all-gather 与 reduce-scatter。
- 下启：当 rank 0 的 CPU 也容纳不下完整 checkpoint 时，不能继续依赖本方案；应预转换为 Distributed Checkpoint，让各 rank 从磁盘读取自己的分片。
