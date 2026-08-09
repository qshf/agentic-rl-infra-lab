# RTX 5090 Packed Training: Blackwell, FlashAttention, and Megatron Decision

> 日期：2026-07-29  
> 状态：已完成 THD GPU spike。原 SGLang 镜像的系统 cuDNN 9.13 不可用；以它派生并
> 升级系统 cuDNN 至 9.25 后，TE fused THD forward/backward/parity 已在 RTX 5090 上通过。

## 1. 问题

Agentic RL rollout 产生的是长度不一的 trajectory。训练侧若使用 padding，长轨迹会决定整个 batch 的 attention 与 activation 成本；若把多条 trajectory 拼平，则必须保证后序 trajectory 不能注意到前序 trajectory。

要实现正确的 packed training，attention 后端必须理解：

```text
sequence lengths = [5, 3]
flat tokens      = [A0 A1 A2 A3 A4 B0 B1 B2]
cu_seqlens       = [0, 5, 8]
```

并在 forward **和 backward** 中保持 A/B 的 attention 边界。这是 loss/gradient 正确性的条件，不只是一个性能优化。

## 2. 服务器事实

5090 服务器已实际验证：

| 项目 | 结果 |
|---|---|
| GPU | 4 x RTX 5090, 32 GiB each |
| 架构 | Blackwell, compute capability `sm_120` |
| PyTorch | `2.13.0+cu130` |
| CUDA | 13.0 |
| FSDP2 | 可用；两卡真实 Qwen 0.6B 一步训练已通过 |
| 单卡 learner 基线 | 512 token、4 step：1022.6 model tokens/s，峰值 5.95 GiB |
| 当前 SGLang 镜像 | 能使用 5090，但不导出 FA2 的 `flash_attn_varlen_qkvpacked_func` |

FSDP 的成功只证明分片训练、NCCL、backward 与 optimizer 正常；它**不**证明 packed attention 可用。

## 3. 已排除的误解

### 3.1 “安装 flash-attn 即可”是错误标准

当前 slime 的 FSDP packing 依赖 FlashAttention-2 风格的变长 sequence 接口。仅能 `import flash_attn` 不够；必须用真实 QKV、`cu_seqlens` 完成 forward/backward。

当前服务器的 SGLang 镜像未导出该 FA2 varlen API，因此它只能继续扮演 rollout 服务，不能直接作为 learner packing 环境。

### 3.2 “FA4 支持 Blackwell，所以可直接替换 FA2”也不成立

FA4 面向 Blackwell/CUDA 13，但当前目标是 slime/Megatron 的 packed **训练**路径。FA4 的 API 不是 FA2 varlen API 的直接替换，且上游 FA4 的 `varlen / packed sequence support` 尚不是可直接依赖的完成能力。

因此，不在 Qwen/slime 代码里自行把 FA2 调用替换成 FA4 调用。

### 3.3 不应继续手工编译 FA2 作为主线

FlashAttention 官方 README 的 FA2 CUDA 支持范围列为 Ampere、Ada、Hopper；RTX 5090 是 Blackwell `sm_120`。即便源码编译成功，也不自动代表得到正确或高性能的 `sm_120` 训练内核。

## 4. 关键发现：Megatron 已经是正确抽象层

最新 `NVIDIA/Megatron-LM` `main`（2026-07-29 查询 commit `bc67abde107ca0a7751208ae142d09ce602e45be`）的标准 SFT/packed 路径为：

```text
flat token batch + cu_seqlens
  -> Megatron PackedSeqParams(qkv_format="thd")
  -> Transformer Engine DotProductAttention
  -> backend selection (FlashAttention / cuDNN / framework fallback)
```

本地 slime 已沿用这条抽象：

- `slime/backends/megatron_utils/data.py` 构造 `PackedSeqParams`，保存 CUDA 上的 `cu_seqlens_q/cu_seqlens_kv`。
- `slime/backends/megatron_utils/model.py` 把它传给 Megatron 模型。
- 最新 Megatron 的 `pretrain_gpt.py` 同样用 `qkv_format="thd"` 构造 packed sequence 参数。

结论：应验证 **Megatron + Transformer Engine 的 THD packed attention**，而不是直接验证 FA2 或 FA4 的 Python 函数。

## 5. 推荐解决方案

### 当前主路径：Megatron + Transformer Engine + cuDNN

Transformer Engine 支持：

- packed `thd` QKV layout；
- `cu_seqlens_q/cu_seqlens_kv`；
- cuDNN attention 与 FlashAttention backend 的自动选择；
- cuDNN attention 的 `sm80+` 架构支持。

这给 RTX 5090 提供了不依赖 FA2 独立内核的可能路径。重点不是预先声称它一定成功，而是让 TE 在真实 5090 上报告实际选择的后端。

### 5.1 后端关系澄清：Blackwell 不等于必须 FA4

对当前 Agentic RL packed training，后端层次为：

```text
Megatron PackedSeqParams (THD + cu_seqlens)
  -> Transformer Engine DotProductAttention
     -> cuDNN fused attention
     -> FlashAttention-2 backend
     -> PyTorch native fallback
```

FA4 是另一个 attention kernel 实现，不是 Megatron 训练必须使用的唯一后端。对 RTX 5090，首先应让最新 Transformer Engine 在真实输入上选择后端，再讨论单独的 kernel。

### 5.2 cuDNN 不是”普通慢 attention”，但有硬件门槛

现代 cuDNN 的 fused attention 有基于 flash algorithm 的 BF16/FP16 arbitrary-sequence 子后端。**但 cuDNN 对 THD（packed）格式的支持有严格的硬件门槛，不是所有 sm80+ 都可用。**

**2026-08-09 实测更正**（见 `07-a100-te-backend-investigation-2026-08-09.md`）：

| 机器 | sm | cuDNN 版本 | THD packed 支持 |
|------|-----|-----------|:---:|
| A100 | 80 | 9.25.0 | ❌ `No_Backend`（任何 mask） |
| 5090 | 120 | 9.25.0 | ✅ `F16_arbitrary_seqlen` |

`tex.get_fused_attn_backend(THD_THD_THD, any_mask)` 在 A100 上全部返回 `No_Backend`，TE 回退到 `UnfusedDotProductAttention`（O(N²) HBM 写回整个注意力矩阵）。TE 源码（`utils.py:993-999`）的门槛是 **sm_120 + cuDNN >= 9.18.1**，A100 sm_80 在 C++ cuDNN 层就没有 THD 实现，不是 Python 环境变量可以绕过的。

**对 A100 的实际结论**：
- TE + THD：语义正确但走 Unfused，O(N²)，不是 cuDNN FusedAttention
- TE + BSHD：走 cuDNN FusedAttention，但 BSHD 需 padding 到 max_seqlen，packing 收益丢失
- **FA2 varlen**：唯一在 A100 上既有正确 packed 语义又有 O(N) HBM 性能的选择

TE 的 cuDNN backend 支持 packed THD 在 5090 sm_120 上成立；对 A100，必须用 FA2 varlen。

### 5.3 FA2 与 FA4 的正确定位

| 后端 | 当前作用 | 是否可直接作为 slime packed-training 解法 |
|---|---|---|
| FA2 | 历史上的 varlen 主路径，公开 `flash_attn_varlen_qkvpacked_func` API 接收 `cu_seqlens` | 尚未在 RTX 5090 上实测通过。仅 import 成功不算；需要 THD/varlen forward、backward、parity、性能四层验证。 |
| FA4 | 面向 Hopper/Blackwell 的新 CuTeDSL kernel，CUDA 13 可通过 `flash-attn-4[cu13]` 单独试验 | 不能直接假定可替换。其公开示例是 dense Q/K/V attention；不能据此推导已有与 Megatron 对齐的 varlen packed training API。 |
| cuDNN via TE | 当前最可能的框架内主路径 | 是。前提是实验确认 TE 对 THD + `cu_seqlens` 选择可用 cuDNN fused backend，且 backward/parity 成立。 |

FA4 可以单独作为“Blackwell dense attention kernel 是否可运行”的实验，但不应先改动 slime/Megatron 的 FA2 调用。FA2 也不是被判定为“绝对不能在 Blackwell 上用”；当前结论仅是其官方显式支持说明没有把 RTX 5090 作为稳定主路径，必须实测。

### 后端选择不是假设，是实验输出

运行时设置：

```bash
NVTE_DEBUG=1
NVTE_DEBUG_LEVEL=2
```

日志必须记录：GPU compute capability、QKV layout、`cu_seqlens`、所选 backend 和失败原因。只有看到有效 fused/cuDNN 路径并完成 backward，才能说 packed attention 在该环境可用。

### 5.4 通过后才运行的 A/B/C benchmark

对同一组固定 QKV/固定 trajectory lengths，使用相同 BF16、dropout、warmup 与重复次数，依次运行：

| 试验 | 环境变量 | 回答的问题 |
|---|---|---|
| A: auto | 默认 | TE 在 RTX 5090 上实际选什么 |
| B: cuDNN only | `NVTE_FLASH_ATTN=0` | cuDNN THD 路径能否正确/多快 |
| C: FA backend only | `NVTE_FUSED_ATTN=0` | 当前 FA2 安装组合能否正确/多快 |
| D: native baseline | `NVTE_FLASH_ATTN=0 NVTE_FUSED_ATTN=0` | 正确性/性能保底基线 |

所有候选后端必须先与 D 比较输出、loss、QKV gradient 的数值误差，再比较 tokens/s 和峰值显存。任何 backend 只要 parity 失败，即使速度快也不能用于 RL 训练。

## 6. 下一实验：V7.1B Megatron/TE THD Spike

### 范围

不启动 SGLang、不执行 Agent rollout、不做完整 GRPO。只验证 attention 后端。

### 输入

```text
两条序列：长度 [5, 3]
QKV layout：THD
cu_seqlens：[0, 5, 8]
dtype：BF16
```

### 硬验收

1. `Transformer Engine DotProductAttention` 完成 forward。
2. 对输出构造标量 loss，`loss.backward()` 完成，且 Q/K/V gradient 全部有限、与 reference 一致；默认
   输入额外要求 Q gradient 非零。长度为 1 的 causal sequence 中 Q/K gradient 可以合法地为零。
3. `NVTE_DEBUG` 输出实际 backend；禁止只凭 import 成功判定。
4. 与 padding baseline 比较，样本 A/B 的 attention 输出、loss 与 gradient 在允许的 BF16 误差内一致。

### 通过后的下一步

1. 把相同 `PackedSeqParams` 接到最小 Megatron GPT forward。
2. 用 V6 保存的一批固定 trajectory 做 train-only packed step。
3. 再恢复真实 rollout，最后才测吞吐。

## 7. 失败分支

| 结果 | 处理 |
|---|---|
| TE 选择 cuDNN/flash backend 且 forward/backward 成功 | 主路径继续，做 parity 与吞吐实验 |
| TE 回退 PyTorch native，但语义正确 | 用作 correctness baseline；单独量性能，暂不宣称 packing 优化完成 |
| TE 无可用 backend 或 backward 失败 | 不改 FA2/FA4 API；调查 TE、cuDNN、Megatron 版本组合 |
| FA4 单独可运行 | 记录为 Blackwell kernel 能力；不直接接 slime，除非已有 packed API 和 parity 测试 |

## 8. 2026-07-29 GPU 实测记录

实验镜像：SGLang CUDA 13 基础镜像 + PyTorch `2.11.0+cu130` + Transformer Engine
`2.17.0` + Megatron Core `0.18.2`。TE 的 PyTorch 扩展必须以
`--no-build-isolation` 编译，否则它会针对隔离环境的另一版 PyTorch 编译，并在导入时出现
未定义 C++ 符号。

### 8.1 THD API 的实测约束

```text
Q/K/V input:  [total_tokens, heads, head_dim]
TE output:    [total_tokens, heads * head_dim]
cu_seqlens:   CUDA int32 prefix sum
mask:         padding_causal  (不是 causal)
```

`qkv_format="thd"` 的边界由 `cu_seqlens` 表示，但 TE 仍要求 mask 名称含 `padding`。
使用 `causal` 会在 forward 前被断言拒绝。和逐条 sequence 调用 PyTorch causal attention
比较时，要把 TE 输出 reshape 回 `[T, H, D]`；这只用于 comparison，不改变模型接口。

### 8.2 实验矩阵与结果

| 试验 | 输入 | TE 实际选择 | forward | backward/parity | 结论 |
|---|---|---|---|---|---|
| A: auto FA4 | `[5,3]`, H=2, D=8 | FlashAttention `4.0.0b15` | FA4 CuTe 编译失败 | 未到 backward | 不能用 |
| B: auto FA4 | `[128,96]`, H=4, D=64 | FlashAttention `4.0.0b15` | 同一 CuTe layout 编译失败 | 未到 backward | 不是玩具尺寸特例 |
| C: `NVTE_FLASH_ATTN=0` | `[5,3]`, H=2, D=8 | Unfused | 成功 | output `0.0078125`；最大 Q/K/V grad error `0.000244` | 通过语义基线 |
| D: `NVTE_FLASH_ATTN=0` | `[128,96]`, H=4, D=64 | Unfused | 成功 | output `0.015625`；最大 Q/K/V grad error `1.43e-6` | 通过语义基线 |
| E: cuDNN 9.19 preload + FA disabled | `[128,96]`, H=4, D=64 | FusedAttention sub-backend 1 | 成功 | causal THD backward `CUDNN_STATUS_BAD_PARAM` | 不能训练 |
| F: 系统 cuDNN 9.25 + FA disabled | `[128,96]`, H=4, D=64 | FusedAttention sub-backend 1 | 成功 | output `0.00390625`；最大 Q/K/V grad error `0.00737` | 通过 |
| G: 系统 cuDNN 9.25 + FA disabled | `[5,3]`, H=4, D=64 | FusedAttention sub-backend 1 | 成功 | output `0`；最大 Q/K/V grad error `0.01624` | 通过 |

试验 C/D 的梯度均为非零且有限。D 的 peak allocated memory 为约 18.7 MiB；这是小 attention
spike 的数值，不是模型训练显存或吞吐基准。

### 8.3 后端证据

默认镜像的 TE debug 配置为 `sm120`、CUDA `13.0`、cuDNN `9.13.0`。它明确拒绝在
Blackwell 上为 THD 开启 fused attention，因为版本低于 `9.18.1`；随后自动选择 FA4。
FA4 的 `flash_attn_varlen_func` 在两组 THD 输入上均于 CuTe 编译阶段报 layout/coordinate
错误。因此“安装到了 FA4”不等于“FA4 packed training 可用”。

PyTorch wheel 还带有 cuDNN `9.19`。用 `LD_PRELOAD` 指向其 `libcudnn.so.9` 后，TE 确实
报告 `cudnn_version=9.19.0` 并选择 fused sub-backend 1；但 backward 失败。这个 preload
仅用于定位动态库问题，**不得**作为 learner 的部署方案。

正确的升级方式是从 `agentic-rl-infra-lab:te-spike` 派生新镜像，在系统动态库层升级
`libcudnn9-cuda-13` 至 `9.25.0.15-1`，而不是改写原 `lmsysorg/sglang:latest` 或 preload
另一份库。该镜像定义在 `docker/Dockerfile.te-cudnn-system-spike`，tag 为
`agentic-rl-infra-lab:te-cudnn-system-spike`。在此镜像中 TE debug 报告
`cudnn_version=9.25.0`，禁用 FA4 后选择 cuDNN fused sub-backend 1，试验 F/G 均完成
forward、backward 和 BF16 parity。

### 8.4 当前决策与下一步

1. 不把自动选择的 FA4 接入 slime/Megatron learner；当前 FA4 varlen THD forward 不能完成。
2. 不把 cuDNN 9.19 preload 接入 learner；forward 成功但训练 backward 失败。
3. learner 环境使用系统 cuDNN 9.25 的派生镜像，并设置 `NVTE_FLASH_ATTN=0`，以强制
   经实测通过的 cuDNN fused 路径。保留 unfused 作为 correctness reference。
4. 下一轮将同一环境接到最小 Megatron GPT，再接 Qwen train-only packed step；两者均需重新
   验证 forward、backward、parity 后才做吞吐。
5. 当前四张 5090 均有其他 vLLM worker 常驻约 28.5 GiB，本文实验只做了小输入 correctness，
   尚未授权或具备条件做可信的性能 benchmark。

## 9. 参考

- [Megatron Core `PackedSeqParams` API](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.packed_seq_params.html)
- [Megatron-LM current `pretrain_gpt.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/pretrain_gpt.py)
- [Transformer Engine attention backends, THD and `cu_seqlens`](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/attention/attention.html)
- [Transformer Engine attention backend environment variables](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/envvars.html)
- [cuDNN attention and Blackwell support](https://docs.nvidia.com/deeplearning/cudnn/latest/operations/Attention.html)
- [FlashAttention official README](https://github.com/Dao-AILab/flash-attention)
- [FA4 packed/varlen status discussion](https://github.com/Dao-AILab/flash-attention/issues/2456)
