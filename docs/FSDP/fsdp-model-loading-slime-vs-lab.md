# FSDP / 大模型初始化加载：方案与优缺点

> 只记录“完整模型在初始化阶段放在哪里、怎么进到各 rank”的几种方案及其优缺点，供选型参考。
> FSDP 一步内的参数生命周期等原理见 [fsdp-principles-large-model-initialization.md](fsdp-principles-large-model-initialization.md)，此处不重复。

核心问题：训练期参数已经分片，但**初始化时**总要先把权重从磁盘读进来。不同方案的差别在于——
完整权重会不会、在哪一层（磁盘/CPU/GPU）、出现几份。这决定了模型能扩到多大。

## 方案 A：每个 rank 各自全量加载（本项目 `02_fsdp_one_step.py`）

每个 rank 各自 `from_pretrained()` 在 CPU 建完整模型 → `fully_shard()` → 所有 rank `to_empty` 只开自己分片的
GPU 存储 → `set_model_state_dict(broadcast_from_rank0=True)` 由 rank 0 切片广播填充。

- **优点**：实现最简单；GPU 上从不出现完整模型（`to_empty` 只开分片），显存安全；无需额外转换或依赖。
- **缺点**：CPU 内存里同时存在 **N 份**完整权重（N = rank 数），读盘也重复 N 次。`broadcast_from_rank0`
  其实只用 rank 0 那份，其余纯浪费。
- **适用**：小模型（≤ 数 B）功能验证、FSDP 正确性实验。**不适合**大模型。

## 方案 B：仅 rank 0 全量 + 其余 meta device + 广播（slime 的 HF 首次加载路径）

rank 0 在 CPU 读真实权重，其余 rank 用 `accelerate.init_empty_weights()` 在 **meta device** 上只建骨架
（零字节）→ `fully_shard()` → `broadcast_from_rank0=True` 把分片发给各 rank。

- **优点**：完整权重从磁盘只读入 **1 份**（rank 0），彻底消掉方案 A 的 N 份 CPU 副本；扩展性大幅提升。
- **缺点**：rank 0 的 CPU（甚至 GPU，取决于实现）仍需容纳一次完整模型，单机内存仍是上限；
  `tie_word_embeddings=True` 的模型与 meta tensor 会 hang，只能退回方案 A。
- **适用**：单卡放不下、但一台机器的 CPU 放得下完整 checkpoint 的中大模型。
- 参考：slime `slime/backends/fsdp_utils/actor.py` 的 `_get_init_weight_context_manager` /
  `_fsdp2_load_full_state_dict`。

## 方案 C：预转分布式 checkpoint（DCP）+ 各 rank 并行加载分片（slime 的 checkpoint 恢复路径）

先一次性把 HF 权重转成按分片布局切好的 **DCP** 格式；之后每个 rank 用 `dcp.load()` **只读自己那一份分片**。

- **优点**：加载/恢复时 CPU、GPU 都不出现完整模型副本；各 rank 并行读盘，恢复快；可在不同并行度间 reshard。
- **缺点**：需要一次性的 HF→DCP 转换（那一步仍要一台内存够大的机器付一次“完整模型进内存”的代价）；
  多一种 checkpoint 格式要维护；首次从 HF 迁移不能省掉转换。
- **适用**：真正的大模型训练与断点恢复——这是“N 卡各自加载各自分片”的理想落地。
- 参考：slime `slime/backends/fsdp_utils/checkpoint.py`、`tools/convert_hf_to_torch_dist.py`；
  [PyTorch Distributed Checkpoint + FSDP2 教程](https://docs.pytorch.org/tutorials/recipes/distributed_checkpoint_recipe.html)。

## 方案 D：模型并行原生分片构建（生产级，参考 Megatron-LM）

Megatron-LM 从**构造阶段**就用模型并行层（`ColumnParallelLinear` / `RowParallelLinear` /
`VocabParallelEmbedding`）让每个 rank 只建自己负责的那部分参数，叠加 TP/PP/DP/EP/CP 多维并行、
分布式优化器（optimizer state 按 DP 分片）、以及并行度无关的分布式 checkpoint（可跨并行布局 reshard）。

- **优点**：任何阶段（初始化、训练、加载）都**没有任何一处**出现完整模型；可扩到千亿～万亿参数；
  多维并行 + 分布式优化器把参数/梯度/优化器状态全部分摊。
- **缺点**：工程复杂度最高，需要按其模型并行 API 组织网络、配置多维并行；从 HF 迁移需专门的权重转换
  （Megatron Bridge 做 HF ↔ Megatron 双向转换）；上手与调试成本高。
- **适用**：生产级超大模型预训练 / 后训练。
- 参考：[NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM)（`megatron/core/` 下的
  `tensor_parallel/`、`distributed/`、`optimizer/` 等模块；分布式 checkpoint 与 Megatron Bridge）。

## 汇总对比

| 方案 | 完整模型出现在 | 读盘次数 | 扩展上限 | 复杂度 |
|---|---|---|---|---|
| A 每 rank 全量 | 每个 rank 的 CPU（N 份） | N | 小模型 | 最低 |
| B rank0 全量 + meta + 广播 | 仅 rank 0 的 CPU（1 份） | 1 | 单机 CPU 内存 | 低 |
| C DCP 各 rank 加载分片 | 仅转换时一次 | 各 rank 只读自己分片 | 大模型 | 中 |
| D Megatron 原生分片 | 从不出现 | 各 rank 只读自己分片 | 超大模型 | 高 |

选型顺序：**能用 A 验证正确性 → 内存不够上 B → 要真正跑大模型上 C → 生产级超大规模用 D**。
本项目教学脚本停在 A 是合适的；A→B→C→D 是随规模递进的选择，而非“越靠后越好”。
