# 第 10 课：分布式 checkpoint 怎样真正恢复训练

## 这课解决什么

只保存模型权重只能用于推理或 warm start，不能保证训练从中断处继续。learner checkpoint 至少需要
同时表达：

```text
model       当前参数
optimizer   Adam 等优化器的历史状态
scheduler   当前学习率进度
rng         随机状态
progress    global_step 与 next_rollout_id
topology    写入 checkpoint 时的 world size
```

算法项目负责决定某个 `next_rollout_id` 对应哪批数据；infra 负责将该游标和张量状态一起持久化，避免
恢复后重复或跳过一次 learner update。

---

## 0. 先记住这几个 PyTorch 固定用法

| 要做的事 | 固定写法 | 作用 |
|---|---|---|
| 获取 FSDP/DCP 状态 | `get_state_dict(model, optimizer)` | 取得模型及优化器的规范状态字典，保留当前分片布局信息。 |
| 写入分布式 checkpoint | `dcp.save({"model": ..., "optim": ...}, checkpoint_id=...)` | 所有 rank 协作写入 model/optimizer 的 tensor shard 与 DCP metadata。 |
| 读入分布式 checkpoint | `dcp.load({"model": ..., "optim": ...}, checkpoint_id=...)` | 按**当前**模型状态字典描述的布局，读取 checkpoint 并在需要时重分片。 |
| 应用读到的状态 | `set_state_dict(model, optimizer, ...)` | 将已读入的规范状态写回 FSDP 模型与 optimizer 对象。 |
| 获得完整 DTensor | `parameter.full_tensor()` | 所有 rank 协作 all-gather，临时得到完整权重，用于验证。 |
| 汇合所有进程 | `dist.barrier()` | 所有 rank 到达相同阶段后才能继续；适合收尾同步。 |
| 关闭通信资源 | `dist.destroy_process_group()` | 每个 rank 释放 NCCL/process-group 资源。 |

本课最容易混淆的是 `get_state_dict()`。它在加载前确实会读取“新建模型当前的值”，但这只是为 DCP
提供恢复目标的参数名、shape、dtype 与当前分片布局；随后 `dcp.load()` 会用 checkpoint 内容填充这份
状态字典，`set_state_dict()` 再把填充后的值写回模型。它不是“读取 checkpoint”的 API。

```text
fresh 模型（不同 seed 的当前值）
   │ get_state_dict：提供目标布局与接收容器
   ▼
model_state / optim_state（开始时仍是 fresh 的值）
   │ dcp.load：按当前 world size 读取并覆盖状态字典
   ▼
model_state / optim_state（保存 checkpoint 的值）
   │ set_state_dict：写回训练对象
   ▼
fresh 模型与 fresh optimizer（恢复后的值）
```

## 先建立一个直觉：checkpoint 是“可继续工作的暂停点”

推理只需要当前的 model 参数；训练还依赖一组会随训练变化的隐藏状态。比如 Adam 会保存每个参数的
一阶、二阶统计量，scheduler 会保存学习率已经走到哪个阶段，数据管道和 RL rollout 则需要知道下一条
数据从哪里开始。如果只保存 model，程序也许能成功启动，但它更像是从旧模型重新 warm start，而不是
从中断处继续训练。

可以把一次完整恢复想成下面这张表：

| 状态 | 作用 | 本课中的字段或组件 |
|---|---|---|
| 模型参数 | 决定当前策略/模型输出什么 | `model` |
| 优化器状态 | 保存 Adam 动量等历史信息 | `optimizer` |
| 学习率状态 | 保存 scheduler 的进度 | `scheduler` |
| 随机数状态 | 尽量延续 dropout、采样等随机序列 | `rng` |
| 训练游标 | 避免重复或跳过更新/rollout | `global_step`、`next_rollout_id` |
| 保存拓扑 | 说明参数 shard 原来如何分布 | `world_size` |

这里的 `components` 是一个最小清单，不是这些文件内容本身。它只能说明 checkpoint 契约要求哪些
东西存在；真正的模型和 optimizer 张量仍然要由 checkpoint backend 写入 shard。

## manifest 到底是什么

manifest 可以理解为 checkpoint 的“目录页”或“提交凭证”。本课的对象会被序列化成类似下面的 JSON：

```json
{
  "components": ["model", "optimizer", "rng", "scheduler"],
  "global_step": 42,
  "next_rollout_id": 9,
  "schema_version": 1,
  "world_size": 2
}
```

对应实现位于 `src/agentic_rl_infra_lab/checkpointing.py`：

1. `CheckpointManifest.__post_init__()` 检查 schema 版本、非负训练游标、正数 `world_size`、组件不重复，
   以及 `model/optimizer/scheduler/rng` 是否齐全。
2. `write_manifest()` 先创建父目录，把 JSON 写入 `manifest.json.tmp`，再调用 `Path.replace()` 替换正式
   文件。这样读者看到的正式文件要么是旧版本，要么是完整的新版本，不会读到写了一半的 JSON。
3. `read_manifest()` 读取 JSON 后调用 `CheckpointManifest.from_dict()`，所以读取过程会再次触发上面的
   校验，而不是把任意字典直接当成合法 checkpoint。
4. 这些校验只保护元数据契约。它们不会检查每个 tensor shard 的 checksum，也不会自动修复缺失 shard；
   生产实现还应记录 shard 列表、大小/校验和、模型配置和数据集版本。

`Path.replace()` 的原子替换是“可见性”保证，不等于所有数据都已经持久化到磁盘。真实的分布式保存流程
仍然需要等待所有 rank 的写入完成，再发布 manifest；对象存储场景通常还需要使用 committed marker 或
版本化前缀，不能简单假设目录 rename 就具备本地文件系统的语义。

## 先写 shard，再发布 manifest

`shard` 的字面意思是“碎片”或“分片”。在这里，它指一个完整训练状态被切分后，由某个 rank 持有和
保存的那一部分。`rank` 是分布式作业中的进程编号；常见配置是一张 GPU 对应一个 rank。

先看一个只有 8 个元素的参数 `W`。单卡训练时，一个进程持有完整参数：

```text
W = [w0 w1 w2 w3 w4 w5 w6 w7]
```

使用两个 rank 做 FSDP/ZeRO 式分片后，逻辑上的 `W` 没有变化，但它在内存中的物理布局可能是：

```text
完整逻辑参数 W
├── rank 0 持有 shard 0: [w0 w1 w2 w3]
└── rank 1 持有 shard 1: [w4 w5 w6 w7]
```

每个 rank 只保存自己持有的部分，可以避免先把整个大模型聚合到一张 GPU 或一台机器上。模型参数可以
分片，Adam optimizer 为每个参数维护的一阶/二阶状态也可以按同样思路分片。这样既降低单个 rank 的
内存压力，也允许多个 rank 并行写 checkpoint。

需要注意，shard 是“逻辑上的 tensor 片段”，不一定与磁盘文件一一对应。checkpoint backend 可能把
同一 rank 持有的多个 tensor 片段打包进一个文件，也可能把它们写进多个文件；metadata 负责记录
“某个参数的哪个区间存在哪个文件的哪个位置”。所以 `rank-0.distcp` 更像装着若干 shard 的容器，不能
简单理解成“完整模型的第 0 个文件”。

并非所有状态都值得分片。本项目的 GPU 实验采用下面的布局：

```text
DCP 分布式保存：model shards + optimizer shards
rank 0 单独保存：scheduler + RNG + global_step + next_rollout_id
最后发布：       manifest.json
```

`scheduler`、训练游标通常很小，集中保存更简单；RNG 在更严格的多 rank 恢复设计中也可能需要保存每个
rank 各自的状态。本课的 `components` 表示恢复所需的逻辑组件，并不表示每个组件都被切成了 shard。

### 为什么 manifest 必须最后发布

假设 rank 0 已经写完自己的 model shard，但 rank 1 写到一半时机器故障。如果此时正式 manifest 已经
存在，恢复程序会把这个目录误认为完整 checkpoint；加载 `W` 时只能找到 `[w0 w1 w2 w3]`，后半段参数
和对应 optimizer 状态却不存在。

正确的发布顺序是：

```text
各 rank 写完 model/optimizer shards
        -> checkpoint backend 确认分布式保存完成
        -> rank 0 写完 scheduler/RNG/训练游标等小状态
        -> 原子发布 manifest.json
```

这里的“完成”不能只理解成某个 rank 执行到了下一行，也不能只靠一个普通 barrier 推断。barrier 只能
说明进程都到达了同步点；backend 还必须确认写请求已经成功结束，生产系统通常还要考虑 flush、fsync
或对象存储上传完成等持久化语义。

manifest 是恢复入口和完成标记，记录 schema、训练游标、world size 以及应该有哪些组件。恢复端只接纳
已经发布 manifest 的 checkpoint，便不会把仍在写入的目录当成有效版本。但当前这个简化 manifest 只
声明逻辑组件，没有逐个记录 shard 路径、大小和 checksum；生产系统要检测文件缺失或损坏，还应增加
这些信息。manifest 不能替代 tensor shard，它只能告诉恢复程序“一个完整版本应当长什么样”。

## world size 改变不是普通 load

FSDP state dict 的布局与 world size 有关。以不同 world size 恢复时，必须由支持 reshard 的 checkpoint
backend 重建目标分片；不能把旧 rank 0 的 shard 当作新 rank 0 的完整状态。manifest 应记录原 world
size，并要求调用方显式开启 reshard 策略。

### 用一个小例子理解 reshard

假设一维参数有 8 个元素，保存时 `world_size=2`：

```text
保存布局：rank 0 -> [0 1 2 3]，rank 1 -> [4 5 6 7]
```

恢复时如果启动 4 个 rank，目标布局可能变成：

```text
目标布局：rank 0 -> [0 1]，rank 1 -> [2 3]，rank 2 -> [4 5]，rank 3 -> [6 7]
```

这不是简单地把旧的 `rank 0` 文件改名为新的 `rank 0` 文件。新的 rank 需要从旧 shard 中读取不同的
区间，必要时还要跨 rank 或跨机器传输。这个“按照源布局读取、按照目标布局写入”的过程就是 reshard。
真实参数还会同时受到 FSDP、tensor parallel、pipeline parallel 等布局影响，因此生产 checkpoint
通常需要保存更丰富的张量元数据，而不只是一个整数 `world_size`。

PyTorch Distributed Checkpoint（DCP）将模型/optimizer state 按 rank 写成多个文件，并在加载时根据目标
rank 的 local chunks 规划需要读取的源区间；所以它支持“用一种拓扑保存、用另一种拓扑加载”。但本课的
`validate_restore_world_size()` 只负责安全门禁：

```text
target_world_size == saved world_size
    -> 直接允许
target_world_size != saved world_size 且 allow_reshard=False
    -> 拒绝，避免误把旧 shard 当成新布局
target_world_size != saved world_size 且 allow_reshard=True
    -> 允许交给支持 reshard 的 backend，函数本身不搬运 tensor
```

因此 `allow_reshard=True` 不是“已经完成重分片”的证明。实际 DCP 加载和权重一致性检查见
`scripts/10_dcp_checkpoint_gpu.py`。

## GPU 实验代码：从新模型到已恢复模型

`scripts/10_dcp_checkpoint_gpu.py` 故意不用保存时的模型对象来验证加载。保存进程已经退出，加载进程会
先构造一个同结构、同 FSDP mesh、但使用不同随机种子的 `fresh` 模型。这个模型不是恢复结果，而是 DCP
加载的目标对象。

```mermaid
flowchart TD
   A[读取 manifest] --> B{保存与恢复的 world size 相同？}
   B -- 是 --> C[允许普通 DCP load]
   B -- 否，且显式允许重分片 --> C
   B -- 否，且未允许 --> X[拒绝恢复]
   C --> D[以 SAVE_SEED 重建 reference 完整权重]
   D --> E[以 FRESH_SEED 构造 fresh 模型和 AdamW]
   E --> F{fresh 初始权重不同于 reference？}
   F -- 否 --> Y[测试失败：无法证明 load 有效]
   F -- 是 --> G[get_state_dict 提供目标状态布局]
   G --> H[DCP load 填充分片状态字典]
   H --> I[set_state_dict 写回 fresh 与 fresh_opt]
   I --> J{full_tensor 与 reference 一致？}
   J -- 否 --> Z[恢复失败]
   J -- 是 --> K[恢复 scheduler 与训练游标]
```

核心代码可按三段理解：

```python
# 1. 这份 reference 是独立的黄金对照，不从 checkpoint 文件读取。
reference = _reference_weight(torch, mesh, local_rank)

# 2. fresh 是布局正确但参数故意错误的恢复目标；其旧值随后必须被覆盖。
fresh, fresh_opt, fresh_sched = _build_and_train(
   torch, mesh, local_rank, FRESH_SEED
)
before = fresh[0].weight.full_tensor().detach().clone()
assert not torch.allclose(before, reference)
```

第二段中运行 `_build_and_train()` 不是为了保留该次训练的结果。FSDP/DCP 仍需要一个已经构造好的模型和
optimizer，才能知道参数名、形状、dtype、Adam state 以及当前 rank 应接收的 shard。不同 seed 保证
`before` 和 `reference` 不同，从而避免“加载没有做任何事但测试碰巧通过”的假阳性。

```python
# 3. 先取得目标状态字典，再由 DCP 覆盖其内容，最后映射回对象。
model_state, optim_state = get_state_dict(fresh, fresh_opt)
dcp.load({"model": model_state, "optim": optim_state}, checkpoint_id=str(ckpt_dir))
set_state_dict(
   fresh,
   fresh_opt,
   model_state_dict=model_state,
   optim_state_dict=optim_state,
)
```

随后实验会执行 `fresh[0].weight.full_tensor()`；这是一项所有 rank 都必须参与的 all-gather，得到完整
权重后才能与 `reference` 比较。仅比较本地 shard 不能完整证明不同 world size 下的布局和所有参数值都
正确。最后 `rank0_extras.pt` 还会恢复 scheduler、RNG 和训练游标；DCP 保存的 `model/optim` 并不自动
包含这些项目自定义的小状态。

## 实验一：CPU manifest 发布与恢复校验

```bash
cd /Users/qshf/my-project/agentic-rl-infra-lab
python3 scripts/10_checkpoint_manifest_contract.py
```

实验写入并读取一个 CPU manifest，确认 `global_step`、`next_rollout_id` 和四类必需组件完整保留；随后
验证不同 world size 的恢复会在未声明 reshard 支持时被拒绝。

这个实验明确证明三件事：

- manifest 写入后可以无损 round trip；
- manifest 构造和读取都会拒绝不完整或非法的恢复元数据；
- world size 改变时，默认策略会拒绝恢复，显式允许后才会通过策略检查。

它没有证明三件事：

- model 或 optimizer 的真实 tensor shard 已经写入；
- 所有 rank 都完成了 durable write；
- backend 能够真的把旧布局重分片成新布局。

要验证后面三件事，需要运行 GPU 版 DCP 实验，并检查加载后的完整权重与保存前的 reference 是否一致。

## 实验二：真实 DCP 分片保存与 reshard

先用两个 rank 保存 FSDP2 model/optimizer shards、rank 0 小状态和 manifest：

```bash
torchrun --standalone --nproc_per_node=2 \
  scripts/10_dcp_checkpoint_gpu.py \
  --mode save \
  --ckpt-dir runs/dcp_ckpt
```

再用一个 rank 加载同一 checkpoint，显式允许 `world_size 2 -> 1` 的 reshard：

```bash
torchrun --standalone --nproc_per_node=1 \
  scripts/10_dcp_checkpoint_gpu.py \
  --mode load \
  --ckpt-dir runs/dcp_ckpt \
  --allow-reshard
```

GPU 实验会用另一随机种子构造待恢复模型，先确认它与 reference 不同，再通过 DCP 加载并比较完整权重；
同时恢复 scheduler、`global_step` 和 `next_rollout_id`。因此它覆盖了 CPU manifest 实验没有执行的真实
tensor shard 读写和 load-time reshard。

## 继续阅读

- [PyTorch Distributed Checkpoint 文档](https://docs.pytorch.org/docs/main/distributed.checkpoint.html)：官方说明 DCP 的多文件分布式保存、load-time resharding、planner 和 metadata。
- [TorchTitan checkpoint 调试文档](https://github.com/pytorch/torchtitan/blob/main/docs/debugging.md)：展示如何用 seed checkpoint 和 DCP resharding 比较不同并行配置下的权重。
- [Universal Checkpointing 论文](https://arxiv.org/abs/2406.18820)：解释为什么大模型不能总是把所有状态合并成一个文件，以及如何让 checkpoint 脱离固定并行拓扑。
- [DeepSpeed ZeRO checkpoint 教程](https://github.com/deepspeedai/DeepSpeed/blob/master/docs/_tutorials/zero.md)：展示 ZeRO checkpoint 的分片、权重合并和“可推理权重”与“可继续训练状态”的区别。
- [分布式 LLM checkpoint 工程实践](https://www.oh-bug.com/posts/distributed-llm-fine-tuning-checkpoint-resume-production/)：从生产故障角度讨论 incomplete shard、optimizer/RNG 丢失、原子提交和 world size 变化。

## 失败说明什么

| 失败 | 优先检查 |
|---|---|
| 恢复后学习率或 loss 曲线突变 | optimizer/scheduler state 未保存或未加载 |
| 恢复后重复 rollout 或跳过数据 | `next_rollout_id` 未和 checkpoint 同步写入 |
| world size 改变后参数错误 | backend 不支持重分片，或未显式启用它 |
| manifest 存在但 shard 缺失 | manifest 在所有 rank 写完前被发布 |
