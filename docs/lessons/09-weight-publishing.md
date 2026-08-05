# 第 9 课：FSDP learner 怎样把新权重发布给 rollout

## 学完要能回答什么

一次 learner 更新后，rollout 不能继续使用旧策略，也不能在“只换了一半层”的状态下开始生成。本课用一个真实 FSDP2 GPU 实验回答三个问题：

1. FSDP 把同一个模型参数分到多张卡后，怎样重新得到完整权重？
2. 完整权重怎样按显存预算分批发送给 rollout？
3. 怎样保证所有 rollout 都准备好新版本后，才允许新请求使用它？

本课先讲 PyTorch 的固定用法，再用一张图串起数据流，最后阅读对应代码。无需先理解本项目的状态机实现。

---

## 0. 先记住这几个 PyTorch 固定用法

| 要做的事 | 固定写法 | 作用 |
|---|---|---|
| 启动多 GPU 进程 | `torchrun --nproc_per_node=4 ...` | 运行 4 个 Python 进程；每个进程是一个 rank，通常绑定一张 GPU。 |
| 初始化通信 | `dist.init_process_group("nccl")` | 建立这些 rank 的 NCCL 通信组。 |
| 查看本卡分片 | `dtensor.to_local()` | 返回当前 GPU 已保存的普通 `Tensor`；不发生通信。 |
| 得到完整参数 | `dtensor.full_tensor()` | 所有 rank 共同收集 shard；每张卡临时得到一份完整普通 `Tensor`。 |
| 汇合所有进程 | `dist.barrier()` | 任何 rank 都要等其他 rank 到达；常用于阶段结束或安全退出。 |
| 关闭通信资源 | `dist.destroy_process_group()` | 每个 rank 都释放自己持有的 NCCL/process-group 资源。 |
| 同步梯度 | `dist.all_reduce(grad)` | 同形状 tensor 逐元素规约；它不会拼接分片，不能替代 `full_tensor()`。 |

最重要的区分是：

```python
local = parameter.to_local()   # 本卡已有的 shard；无通信
full = parameter.full_tensor() # all-gather 语义；每张卡得到完整参数
```

如果先写 `parameter.to_local()`，得到的是普通本地 `Tensor`。它没有 device mesh、分片布局和 `full_tensor()` 方法，因此不能再把其他卡的 shard 收回来。

FSDP2 的最小初始化骨架如下。真实模型通常会先从内到外包装 transformer block，再包装根模型；这里省略自动 wrap 策略，只展示固定的分布式 API 顺序：

```python
import os
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
dist.init_process_group("nccl", device_id=local_rank)

# 4 卡例子：每个 rank 都构造同一张 mesh，FSDP 用它确定 shard 布局。
mesh = init_device_mesh("cuda", (dist.get_world_size(),), mesh_dim_names=("dp",))
model = fully_shard(model, mesh=mesh)

# 此后 model.named_parameters() 取到的参数可表示为 DTensor。
```

---

## 1. 一次发布的全流程

```mermaid
flowchart TD
    A[1. Learner 完成一步训练<br/>FSDP 参数仍是各卡 shard] --> B[2. 所有 rank 建立相同参数目录<br/>name -> DTensor]
    B --> C[3. 按相同顺序调用 full_tensor<br/>all-gather 后每卡临时有完整 tensor]
    C --> D[4. 按完整字节数分 bucket<br/>限制临时显存和单次传输大小]
    D --> E[5. 发送真实 tensor payload<br/>生产环境：IPC / NCCL / RPC]
    E --> F[6. 每个 rollout 写入 pending 版本<br/>并确认本 bucket 已收到]
    F --> G{所有 rollout<br/>全部 bucket 都确认？}
    G -- 否 --> H[保持 active_version 为旧版本<br/>拒绝切换]
    G -- 是 --> I[7. 原子 activate 新 version<br/>新请求开始使用新权重]
    I --> J[释放临时完整 tensor<br/>恢复生成]
```

按图理解：

1. **FSDP 常态**：每张 GPU 只存同一参数的一个 shard，节省显存。
2. **相同目录**：所有 rank 都有相同参数名，但同名 value 是不同的本地 shard。
3. **汇聚**：`full_tensor()` 让各 rank 共同收集 shard；只让 rank 0 调用会等待其他 rank，最终卡住。
4. **分桶**：不同时汇聚整个模型，只处理一个受大小限制的 bucket。
5. **传输**：这里才是生产环境把 tensor 交给 SGLang/rollout 的数据面。
6. **staging**：rollout 收到的权重先不可见，避免半个模型新、半个模型旧。
7. **激活**：所有 rollout 确认完整后，再统一推进可见版本。

---

## 2. 从 FSDP 分片到完整 tensor

假设有 4 张卡，embedding 的全局形状是 `(151936, 1024)`。FSDP 沿第 0 维切分后，每张卡平时保存：

$$
(37984, 1024), \qquad 37984 \times 4 = 151936
$$

也就是：

```text
rank 0: weight[     0 :  37984, :]
rank 1: weight[ 37984 :  75968, :]
rank 2: weight[ 75968 : 113952, :]
rank 3: weight[113952 : 151936, :]
```

### 2.1 参数名相同，实际数据不同

```python
# 每个 rank 都执行；不会复制模型参数。
params_by_name = dict(model.named_parameters())

# 这里只保存“完整参数”的描述：名称和完整字节数，不保存 tensor 数据。
specs = [
    ParameterSpec(name=name, bytes=parameter.numel() * parameter.element_size())
    for name, parameter in model.named_parameters()
]

parameter = params_by_name["model.embed_tokens.weight"]
```

四个 rank 都能用相同字符串取到 `model.embed_tokens.weight`，这保证它们会处理同一个**逻辑参数**。
但每个 rank 取到的 `parameter` 都是一个 DTensor，内部本地存储不同的 shard。名称负责让所有 rank 的通信顺序一致；真正知道“谁持有哪一片”的，是 DTensor 的 device mesh 和 `Shard(dim=...)` 布局。

### 2.2 检查 shard 与完整参数

```python
parameter = params_by_name[spec.name]  # 保持为 DTensor

local = parameter.to_local()           # 当前 GPU 的 shard，不通信
full = parameter.full_tensor()          # 所有 rank 一起通信，返回完整普通 Tensor

assert local.numel() < full.numel()
assert full.numel() == parameter.numel()
assert full.numel() * full.element_size() == spec.bytes
```

这三行断言分别说明：本卡平时只存一部分、`full_tensor()` 确实生成了完整大小、完整大小和发布计划一致。
实际四卡运行中，各 rank 的 `local_sample`/`local_sum` 通常不同，而 `full_sample`/`full_sum` 应相同。

`full_tensor()` 不是 `all_reduce`：

| 操作 | 输入 | 输出 | 常见用途 |
|---|---|---|---|
| `all_reduce(SUM)` | 每个 rank 一份同形状 tensor | 每个 rank 得到逐元素相加的同形状 tensor | 梯度同步 |
| `full_tensor()` | 每个 rank 持有同一逻辑参数的不同 shard | 每个 rank 得到拼好的完整 tensor | FSDP 参数汇聚、导出或发布 |

例如 `[1, 2]` 与 `[3, 4]` 做 `all_reduce(SUM)` 得到 `[4, 6]`；它没有变长，也没有拼接。
`full_tensor()` 的效果才是把不同 slice 按原位置拼回去。

---

## 3. 分桶、临时显存与本实验代码

完整 embedding 有 $151936 \times 1024 = 155582464$ 个 bf16 元素，约 $296.75\ \text{MiB}$。FSDP 常态下，每卡只存约 $74.19\ \text{MiB}$；调用 `full_tensor()` 时，每张卡都要临时 materialize 约 $296.75\ \text{MiB}$ 的完整 tensor，另可能有通信内部缓冲。

因此发布不能一次汇聚整个模型，而应按**完整参数字节数**规划 bucket：

```python
buckets = plan_parameter_buckets(specs, max_bucket_bytes)

for bucket in buckets:
    # 所有 rank 对相同 bucket、相同参数顺序执行集合通信。
    gathered = [
        params_by_name[spec.name].full_tensor()
        for spec in bucket
    ]

    # 本实验只记录“哪个 rollout 已拿到哪些参数”。
    for replica in publisher.replicas:
        publisher.stage_bucket(replica.name, version, bucket)

    del gathered  # 当前 bucket 的完整临时 tensor 可以释放
```

这里的 `gathered` 只是 Python 列表变量名，不是 PyTorch 的 `gather` 通信操作。真正的通信发生在 `full_tensor()`。这个实验刻意测量了 FSDP 汇聚成本，但**没有把 `gathered` 中的 tensor 真正发给 rollout**；`stage_bucket()` 只接收参数名和字节数。

因此本实验验证的是：

```text
真实 all-gather 的时间/显存 + “未收齐不得切版本”的控制面语义
```

而不验证：

```text
tensor 怎样通过网络写进真实 SGLang 引擎
```

---

## 4. 版本：为什么不能收到一半就切换

每个 rollout 有两个概念状态：

```text
active_version  : 当前处理请求的完整旧权重
pending_version : 正在接收的新权重，尚不可用于生成
```

最小控制逻辑是：

```python
for replica in publisher.replicas:
    publisher.stage_bucket(replica.name, version, bucket)

# 仅当每个 replica 都已登记所有参数名时才成功。
publisher.commit(version)
```

如果一个 rollout 漏了某个 bucket，`commit(version)` 会抛出错误，所有 rollout 保持旧的 `active_version`。否则一次生成可能使用新 embedding 和旧 decoder，这时它不再属于任何一个明确的 policy version。

`dist.barrier()` 与 `dist.destroy_process_group()` 是多进程退出时的固定收尾：前者让所有 rank 走到同一阶段，后者让每个 rank 释放自己的 NCCL/process-group 资源。它们不负责权重版本切换。

---

## 5. 生产环境怎样真正传 tensor：参考 `slime-agentic`

当前实验的状态机不存 tensor；真实系统需要把第 3 节的 `gathered` 替换为实际数据面。参考本机 `/Users/qshf/my-project/slime-agentic` 的 FSDP + SGLang 路径，可归纳为：

```mermaid
flowchart LR
    A[训练完成] --> B[等待正在生成的 rollout 结束]
    B --> C[weight_version 加一]
    C --> D[FSDP DTensor 异步变为 Replicate]
    D --> E[按字节分 bucket]
    E --> F{部署方式}
    F -->|colocate| G[Gloo gather_object<br/>Ray 调 engine]
    F -->|non-colocate| H[Ray 传名称/dtype/shape<br/>临时 NCCL broadcast tensor]
    G --> I[SGLang 加载 bucket]
    H --> I
    I --> J[缓存处理与版本确认]
    J --> K[恢复生成]
```

图中的每一步对应的含义：

1. **等待生成结束**：异步训练会在更新前等待 in-flight rollout，避免一次生成中途换权重。
2. **版本号**：每次更新递增 `weight_version`，并随更新请求传给 engine。
3. **FSDP 汇聚**：生产代码可用 `redistribute(Replicate(), async_op=True).to_local()`；它与 `full_tensor()` 的目标相同，区别是可先异步发起，再在发送前 `wait()`。
4. **colocate 路径**：按 dtype flatten 后使用 Gloo `gather_object` 汇到源 rank，再由 Ray 调用 engine。
5. **non-colocate 路径**：先通过 Ray 给 engine 发 `names/dtypes/shapes` 元数据，再在临时 NCCL group 中 broadcast 实际 tensor。
6. **SGLang 加载**：HTTP 请求主要负责控制和元数据；源码注释说明 tensor 更新路径的真实权重直接在 GPU 间复制。

最简生产伪代码如下。`transport` 和 `engine` 代表真实传输/服务接口，不能用本实验的 metadata 状态机替代：

```python
import asyncio

async def publish(model, engines, version, max_bucket_bytes):
    await scheduler.wait_until_no_generation_in_flight()

    for bucket in plan_parameter_buckets(full_parameter_specs(model), max_bucket_bytes):
        # 所有 learner rank 都按同一顺序参与 FSDP 汇聚。
        full_tensors = [
            dict(model.named_parameters())[spec.name].full_tensor()
            for spec in bucket
        ]

        metadata = [
            (spec.name, tensor.dtype, tuple(tensor.shape))
            for spec, tensor in zip(bucket, full_tensors, strict=True)
        ]
        await asyncio.gather(*(engine.begin_bucket(version, metadata) for engine in engines))
        await transport.send(full_tensors, engines)  # IPC、NCCL、RDMA 等真实 payload 传输
        await asyncio.gather(*(engine.ack_bucket(version, bucket) for engine in engines))
        del full_tensors

    # 仅全部 bucket 都成功后，才让新版本对新请求可见。
    await asyncio.gather(*(engine.activate(version) for engine in engines))
    await asyncio.gather(*(engine.flush_cache() for engine in engines))
    versions = await asyncio.gather(*(engine.get_weight_version() for engine in engines))
    assert set(versions) == {version}
```

这段伪代码表达的是理想协议：失败时不激活新版本。具体 SGLang server 是否有独立 pending buffer、如何实现 atomic swap，必须继续核对该版本 SGLang 的 server 实现；不能只从 learner 侧调用名称推断。

---

## 6. 运行与复习

先跑 CPU 状态机，观察“不完整版本不能 commit”：

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/09_weight_publish_contract.py
```

再用四卡检查真实 `params_by_name` 中的 DTensor shard 与 `full_tensor()` 结果：

```bash
torchrun --standalone --nproc_per_node=4 \
  scripts/09_fsdp_weight_publish_gpu.py \
  --model-path /models/Qwen3-0.6B \
  --inspect-first-parameter
```

最后跑完整 GPU 实验：

```bash
torchrun --standalone --nproc_per_node=2 \
  scripts/09_fsdp_weight_publish_gpu.py \
  --model-path /models/Qwen3-0.6B \
  --replicas 2 \
  --max-bucket-gib 0.25
```

复习时只检查这五句话：

1. 同名参数在每个 rank 上是同一个逻辑参数，但本地存储是不同 shard。
2. `to_local()` 只看本卡 shard；`full_tensor()` 才让所有 rank 拼出完整参数。
3. `full_tensor()` 是 all-gather 语义，不是 `all_reduce`；所有 rank 必须按相同顺序调用。
4. bucket 限制每次完整参数临时 materialize 的显存，而不允许半个版本提前启用。
5. 本实验只模拟 rollout 的版本控制；生产系统还必须发送真实 tensor、加载、确认并安全切换版本。
