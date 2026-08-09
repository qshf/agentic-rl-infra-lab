# 第 4 课：packing 为什么必须由 attention 知道边界

## 这课解决什么

padding 很简单，但浪费计算。比如长度 `[5,3]` 的两条轨迹组成 dense batch 时，必须按照两条长度 5
的序列计算；第二条轨迹的 2 个 padding token 仍会占用 attention 与 activation 的空间。

packing 只把真实 token 连起来：

```text
A:    A0 A1 A2 A3 A4
B:                   B0 B1 B2
flat: A0 A1 A2 A3 A4 B0 B1 B2
cu_seqlens: [0, 5, 8]
```

`cu_seqlens` 是 prefix-sum 边界表：A 是 `[0, 5)`，B 是 `[5, 8)`。attention 必须使用这张表；
否则 B 的 token 会注意到 A，causal mask 也无法修复这个跨样本泄漏，训练语义和梯度都会错误。

本课有两个带 `04_` 前缀的 GPU 脚本，但职责不同：

```text
scripts/04_flash_attn_preflight.py      环境预检：FA2 varlen kernel 能否执行 forward/backward
scripts/04_megatron_te_thd_spike.py    正确性实验：TE packed attention 是否与逐序列 reference 一致
```

`04_flash_attn_preflight.py` 是可选的 FA2 兼容性探针，只回答当前 GPU、CUDA 和 FlashAttention 安装
能否执行 FA2 varlen API；能 import 但 kernel 无法在当前 GPU 上运行时，它也会失败。当前 5090 主路线
设置 `NVTE_FLASH_ATTN=0` 并使用 cuDNN，因此本课主实验不要求该预检通过。详细环境决策见
[`docs/02-docker-flash-attention.md`](../02-docker-flash-attention.md)。

`04_megatron_te_thd_spike.py` 才是本课的 correctness spike。它不训练模型、不测吞吐；它证明
`PackedSeqParams` 使用的 THD 边界字段可被 Transformer Engine（TE）正确执行，并且 forward 与 backward
都和逐条序列的 PyTorch 参考实现一致。它不验证 Megatron 模型层是否正确传递这些字段。

## 先记住 THD

`thd` 是 Q/K/V 的形状约定，不是某种 attention 算法：

```text
T = 所有轨迹拼起来的 token 总数
H = attention heads 数量
D = 每个 head 的维度

Q/K/V input = [T, H, D]
```

对于命令中的 `--lengths 128,96 --heads 4 --head-dim 64`：

```text
T             = 128 + 96 = 224
Q/K/V input   = [224, 4, 64]
cu_seqlens    = [0, 128, 224]  # CUDA int32
TE output     = [224, 256]     # 256 = H × D
```

TE 将 THD 输出展平为 `[T, H * D]`。脚本随后仅为比较目的将输出 reshape 回 `[T, H, D]`；这不改变
实际模型接口。

## Packed attention 到底计算什么

它的理论仍然是 **scaled dot-product attention（缩放点积注意力）**，不是另一种新的注意力公式。
变化只在于：普通 dense batch 用 padding 和一个大 mask 表示序列边界；packed attention 则把所有有效
token 拼成一个 THD 张量，并把边界作为 `cu_seqlens` 显式传给 attention kernel。

### 先看单条 causal 序列

取一条长度为 $L$ 的序列和某个 attention head。令：

$$
Q, K, V \in \mathbb{R}^{L \times D}
$$

第 $i$ 个 query 对第 $j$ 个 key 的 attention score 为：

$$
S_{ij} = \frac{Q_i K_j^\mathsf{T}}{\sqrt{D}} + M_{ij}
$$

causal mask $M$ 的规则是：

$$
M_{ij} =
\begin{cases}
0, & j \leq i \\
-\infty, & j > i
\end{cases}
$$

因此位置 $i$ 只能看到当前位置和此前 token，不能看到未来 token。对每个 query 的一行 scores 做 softmax，
再用概率加权 $V$：

$$
P_{i:} = \operatorname{softmax}(S_{i:}),
\qquad
O = PV
$$

这就是 PyTorch `scaled_dot_product_attention(..., is_causal=True)` 与 TE 都要实现的核心计算。

### 两条 packed 序列如何避免互相看见

以本实验的 lengths `[128, 96]` 为例，`cu_seqlens = [0, 128, 224]` 将 flat token 下标切为：

```text
序列 0：flat [0,   128)  ，长度 L₀ = 128
序列 1：flat [128, 224)  ，长度 L₁ = 96
```

概念上，它等价于一个 $224 \times 224$ 的 block-diagonal causal mask：

```text
         key token
       sequence 0       sequence 1
query 0    causal 128×128      全部屏蔽
query 1      全部屏蔽       causal 96×96
```

例如 flat 下标 130 是序列 1 内的相对位置 2。它可以注意序列 1 的 flat 下标 128、129、130，
但绝不能注意序列 0 的任何下标 0--127。形式化地，若序列 $r$ 的起止位置是：

$$
b_r = \operatorname{cu\_seqlens}[r],
\qquad
e_r = \operatorname{cu\_seqlens}[r+1]
$$

则 flat query $p=b_r+i$ 只允许访问：

$$
j \in [b_r,\, b_r+i]
$$

任何不在该区间的 key 都是无效位置。TE 使用 `cu_seqlens_q`、`cu_seqlens_kv` 和
`max_seqlen_q`、`max_seqlen_kv` 将这一规则传给变长 kernel；它不必真的分配完整的
$224 \times 224$ mask，也不必为第二条序列补出 32 个 token。

### 为什么需要 `padding_causal`

在这个脚本里，边界没有通过一个显式的二维 mask 张量表示，而是由 `cu_seqlens` 表示。TE 的接口仍用
`attn_mask_type="padding_causal"` 标注两项语义：

1. **padding/边界语义**：不同 packed sequence 之间完全不可见；
2. **causal 语义**：同一 sequence 内只能看到当前位置及之前的位置。

这不是指输入里真的插入了 padding token；它是 TE 对“带 sequence 边界的 causal attention”使用的
接口标签。

### 多 head 与输出形状

上述 $QK^\mathsf{T}$、softmax、$PV$ 会对每一个 head 独立计算。对于本实验：

```text
每个 head：Q/K/V [224, 64]，但依 cu_seqlens 分为 [128, 64] 和 [96, 64]
4 个 heads：分别计算后得到 [224, 4, 64]
TE 输出：将最后两维拼接为 [224, 4 × 64] = [224, 256]
```

### backward 在验证什么

脚本使用：

$$
L = \operatorname{mean}(O^2)
$$
$$
\frac{\partial L}{\partial O} = \frac{2O}{N}
$$

autograd 再经由 $O=PV$、$P=\operatorname{softmax}(S)$ 和
$S=QK^\mathsf{T}/\sqrt{D}+M$ 计算 $\partial L/\partial Q$、$\partial L/\partial K$、
$\partial L/\partial V$。因为跨 sequence 的 $M_{ij}$ 恒为 $-\infty$，这些位置的 softmax 概率为
0，也不会产生跨样本的梯度贡献。

这就是脚本不仅比较输出，也比较 Q/K/V 三个梯度的原因：只验证 forward 正确还不够；训练时真正更新
参数的是 backward 产生的梯度。

### 为什么 packed 会节省计算

attention 的 score 数量随每条序列长度平方增长。若把 `[128,96]` 补齐为长度 128 的 dense batch，
每个 head 要处理的 score 数量为：

$$
2 \times 128^2 = 32768
$$

packed 后只计算有效的两个对角块：

$$
128^2 + 96^2 = 25600
$$

本例因此少计算 $7168$ 个 score，约减少 $21.9\%$。长度差异越大、padding 越多，收益通常越明显。

**但这个节省能否实现，取决于 attention 后端是否真正理解 packed 边界：**

| 后端 | 能否节省计算 | 说明 |
|------|:---:|------|
| FA2 varlen（`cu_seqlens`） | ✅ | kernel 按块处理有效 token，跨样本的 tile 根本不分配 |
| TE cuDNN THD（sm_120 + cuDNN>=9.18.1）| ✅ | cuDNN FusedAttention tiled 路径，读取 cu_seqlens |
| TE cuDNN THD（sm_80 / A100）| ❌ | cuDNN 对 THD 返回 No_Backend，回退 UnfusedDotProductAttention，O(N²) HBM 写回整个矩阵 |
| TE + BSHD（padded）| ❌ | 需 padding 到 max_seqlen，计算量按 padding 后大小算 |
| SDPA（`F.scaled_dot_product_attention`）| ❌ | 接受 `[B,H,S,D]` 格式，必须 padding，无法接受 cu_seqlens |

**A100 (sm_80) 上的实际情况（2026-08-09 实测确认）**：`tex.get_fused_attn_backend(THD_THD_THD)` 对所有 mask 类型返回 `No_Backend`，TE 回退到 `UnfusedDotProductAttention`——它把完整 N×N 注意力矩阵写 HBM 再读回，tokens×2 时间 ×6×（超过理论 O(N²) 的 4×）。在 A100 上，FA2 varlen 是唯一既有 packed 语义又节省计算的后端。详见 `docs/07-a100-te-backend-investigation-2026-08-09.md`。

### 与当前 `attention(...)` 调用的对应关系

| 脚本参数 | 计算中的含义 |
|---|---|
| `query`、`key`、`value` | 4 个 head 的 Q/K/V；每个 head 是两段 `[128,64]`、`[96,64]` 矩阵。 |
| `qkv_format="thd"` | leading dimension 是有效 token 总数 $T=224$，没有显式 batch 维度或 padding token。 |
| `cu_seqlens_q`、`cu_seqlens_kv` | 指明两个 block 的边界 `[0,128)`、`[128,224)`；本 self-attention 中 Q 与 K/V 边界相同。 |
| `max_seqlen_q`、`max_seqlen_kv` | 提供最大段长 128，避免 TE 为推断它发生 GPU--CPU 同步。 |
| `attn_mask_type="padding_causal"` | 同时施加序列边界和同序列内的 causal 规则。 |
| `output` | 各 head 的 `[224,64]` 结果被拼接为 `[224,4\times64]=[224,256]`。 |

### 延伸阅读

- [Attention Is All You Need（原始论文）](https://arxiv.org/abs/1706.03762)：scaled dot-product 与 multi-head attention 的来源。
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)：Q/K/V、softmax 和多头注意力的图解入门。
- [Transformer Engine Attention 文档](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/examples/attention/attention.html)：`thd`、`cu_seqlens`、mask 与后端支持的权威 API 说明。

## 脚本如何验证正确性

按 `scripts/04_megatron_te_thd_spike.py` 的执行顺序，验证分为两条互不干扰的计算链：

```text
同一份随机 Q/K/V 数值
        ├─ TE: DotProductAttention(thd, cu_seqlens) ──> output ──> loss.backward()
        └─ PyTorch: 每条序列单独 causal attention ──> reference ──> reference_loss.backward()
```

### 1. 建立 packed 边界契约

脚本将 `lengths` 做前缀和得到 `cu_seqlens`，并构造：

```python
PackedSeqParams(
    qkv_format="thd",
    cu_seqlens_q=cu_seqlens,
    cu_seqlens_kv=cu_seqlens,
    max_seqlen_q=max(lengths),
    max_seqlen_kv=max(lengths),
    total_tokens=sum(lengths),
)
```

Q/K/V 都是 CUDA 上、`bfloat16`、且 `requires_grad=True` 的随机张量。TE 调用使用：

```text
qkv_format     = thd
attn_mask_type = padding_causal
```

虽然 THD 没有实际填充的 token，TE 对带 `cu_seqlens` 的此路径仍要求 mask 名称为
`padding_causal`；不要替换为 `causal`。

### 2. 为 reference 建立独立求导链

参考输入由下式创建：

```python
ref_query = query.detach().clone().requires_grad_(True)
```

`detach()` 切断 reference 与 TE 前向图的关系，`clone()` 使其拥有独立存储，
`requires_grad_(True)` 则让它作为新叶子张量重新参与求导。因此 TE 的梯度保存到 `query.grad`，
参考实现的梯度保存到 `ref_query.grad`，可以公平比较而不会互相累积。

### 3. 使用数值探针触发 backward

两个分支都使用相同的标量探针损失：

```python
loss = output.float().square().mean()
```

它对应：

$$
L = \frac{1}{N}\sum_{i=1}^{N} y_i^2
$$

其中 $y_i$ 是 attention 输出元素。这里不是语言模型训练的真实 loss；它只保证每个输出元素都参与
反向传播，从而能够检查 Q/K/V 的梯度是否有限且与 reference 一致。默认输入下，脚本还要求 TE 的 Q
梯度范数非零，以确认反向图确实被执行；K/V 的梯度不以“非零”作为通用条件，因为长度为 1 的 causal
sequence 中 Q/K 梯度可以合法地为零。

### 4. reference 绝不跨越序列边界

`padded_reference()` 按每个 `length` 切分 flat Q/K/V，对每一段分别调用 PyTorch
`scaled_dot_product_attention(..., is_causal=True)`，再将结果拼回 `[T, H, D]`。因此第二条序列
只会访问自己的 K/V，正好是 `cu_seqlens` 应在 TE 路径中保证的语义。

最后脚本比较：

```text
TE output       vs reference_output
query.grad      vs ref_query.grad
key.grad        vs ref_key.grad
value.grad      vs ref_value.grad
```

最大绝对误差阈值为 `0.08`，以容纳 BF16 与不同 fused kernel 的数值舍入误差。比较前，脚本会分别
检查 TE 与 reference 的 output、Q/K/V 梯度全部有限；同时默认输入下 TE 的 Q 梯度范数必须非零。

## 在 5090 上运行

首次构建时，先构建 TE 基础镜像，再构建系统 cuDNN 9.25 的实验镜像。以下命令在 Docker **宿主机**的
仓库根目录执行；`/workspace/agentic-rl-infra-lab` 是容器内路径，不能作为宿主机路径假定。

```bash
cd /path/to/agentic-rl-infra-lab
bash docker/build_te_spike.sh
bash docker/build_te_cudnn_system_spike.sh
bash docker/start_te_cudnn_system_lab.sh
```

这个 spike 不读取模型，因此启动容器不需要 Qwen 路径。若后续要运行 FSDP/Qwen 实验，再将模型目录作为
`start_te_cudnn_system_lab.sh` 的第一个参数传入。

脚本默认参数就是 `[128,96]`、4 heads、每 head 64 维；下方的容器命令可省略参数而使用这些默认值。
从宿主机指定一张空闲物理卡，并禁用当前不通过的 FA4 varlen 自动路径：

```bash
docker exec \
  -e CUDA_VISIBLE_DEVICES=0 \
  -e NVTE_FLASH_ATTN=0 \
  -e NVTE_DEBUG=1 \
  -e NVTE_DEBUG_LEVEL=2 \
  agentic-rl-te-cudnn-lab \
  python scripts/04_megatron_te_thd_spike.py --lengths 128,96 --heads 4 --head-dim 64
```

`--gpus all` 只让容器看见全部 GPU，不会为训练腾出显存。先用 `nvidia-smi` 选择空闲物理卡；该选择
映射到容器内的 `cuda:0`。`NVTE_DEBUG` 变量不是脚本的通过条件，但脚本会把它们的当前值写入 JSON，
便于将该次结果与 TE 后端日志对应起来。

## 如何阅读结果

一次通过的输出类似：

```json
{
  "qkv_format": "thd",
  "sequence_lengths": [128, 96],
  "cu_seqlens": [0, 128, 224],
  "te_output_shape": [224, 256],
  "output_max_abs_error": 0.00390625,
  "q_grad_max_abs_error": 0.007365226745605469,
  "k_grad_max_abs_error": 0.006639242172241211,
  "v_grad_max_abs_error": 0.003259897232055664,
  "te_grad_norm": 0.03609615936875343
}
PASSED: TE THD forward/backward and per-sequence parity
```

字段的验收含义：

| 字段 | 应满足的条件 | 说明 |
|---|---|---|
| `qkv_format` | `thd` | 验证的是 packed THD 路径，而非普通 dense attention。 |
| `cu_seqlens` | `[0, 128, 224]` | 边界必须由输入 lengths 的 prefix sum 决定。 |
| `te_output_shape` | `[224, 256]` | 验证 $T=224$ 和 $H \times D=256$ 的输出接口。 |
| `*_max_abs_error` | 最大值不超过 `0.08` | 在 output 和所有 Q/K/V 梯度均有限后，TE 与逐序列 reference 在 BF16 容差内一致。 |
| `te_grad_norm` | 有限且非零（默认输入） | TE backward 实际计算了 Q 的梯度；长度为 1 的 sequence 不适用这个额外探针。 |
| `peak_memory_bytes` | 仅记录，不作为性能结论 | 这是本次小 attention spike 的峰值分配，不是完整模型显存。 |
| 最后一行 | 必须出现 `PASSED` | 所有数值与梯度检查都通过。 |

`absl.logging is not installed` 是 Megatron 的可选日志依赖警告，不会改变此正确性检查；需要去掉它时，
在实验环境安装 `absl-py` 即可。

## 后端日志与失败排查

启用 `NVTE_DEBUG=1`、`NVTE_DEBUG_LEVEL=2` 后，TE 日志应记录实际 backend 与 QKV layout。当前经过
验证的 5090 **attention-spike 环境**是：系统 cuDNN 9.25 + `NVTE_FLASH_ATTN=0`，此时 TE 可选择 cuDNN
fused attention 并完成本脚本的 forward/backward/parity。它仍不是完整 learner 验证。

不要只因看到 `Selected backend = FusedAttention` 或能 `import transformer_engine` 就判定成功；唯一的
硬验收是本脚本最终打印：

```text
PASSED: TE THD forward/backward and per-sequence parity
```

若 debug 日志显示 FlashAttention/FA4，或 forward/backward 失败，先确认是否遗漏了
`NVTE_FLASH_ATTN=0`，再查阅[后端决策记录](../03-blackwell-megatron-packing-decision.md)中的版本矩阵和
失败分支。该 spike 只证明 attention correctness；将相同 `PackedSeqParams` 接入最小 Megatron GPT、
再接完整 learner 后，仍须分别验证 forward、backward 与吞吐。
