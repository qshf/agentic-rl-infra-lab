# RTX 5090 三路 packed attention 实验报告（2026-08-09）

> 机器：RTX 5090 32 GiB，sm_120，cuDNN 9.25，PyTorch 2.13+cu130，TE 2.17  
> 脚本：`scripts/06_attn_backend_throughput.py`  
> 容器：`bench5090`（`ssh root@223.109.239.36 -p 15016`）  
> 环境构建：见 `docker/Dockerfile.te-cudnn-system-spike`

---

## 1. 三条路线的设计与目标

Agentic RL 训练侧需要 **packed attention**：把一个 batch 内不同长度的 trajectory flat 拼成
`[T, H, D]`，用 `cu_seqlens` 标注边界，避免 padding token 占用计算。本实验验证三条候选路线在
5090 上的**吞吐**表现，A100 对比见第 5 节。

| 路线 | 接口 | packed 语义 | 关键条件 |
|------|------|:-----------:|---------|
| FA2 varlen | `flash_attn_varlen_func(cu_seqlens_q, cu_seqlens_k)` | ✅ | FA2 wheel 支持 sm_120 |
| TE cuDNN | `DotProductAttention(qkv_format="thd", PackedSeqParams)` | ✅ | sm_120 + cuDNN ≥ 9.18.1 |
| SDPA | `F.scaled_dot_product_attention(q, k, v)` | ❌ | 接受 `[B,H,S,D]`，必须 padding |

SDPA 没有 packed 语义——它不接受 `cu_seqlens`，需要 padding 到 `max_seqlen`。本实验把它放在对照组，
展示"不理解边界的 baseline" 性能，帮助判断两条 packed 路线真正节省了多少计算。

---

## 2. 路线 A：FA2 varlen

### 2.1 接口与工作原理

```python
flash_attn_varlen_func(
    q=q,               # [T, H, D]
    k=k,
    v=v,
    cu_seqlens_q=cu_seqlens,   # [0, L0, L0+L1, ...]  int32
    cu_seqlens_k=cu_seqlens,
    max_seqlen_q=max(lengths),
    max_seqlen_k=max(lengths),
    causal=True,
)
```

FA2 的 IO-aware 算法按 tile 处理：tile 内的 QK^T 不写出 HBM，直接做 softmax 和 V 加权
后写出输出 tile。`cu_seqlens` 让 kernel 在切换样本边界时重置 tile，跨样本 tile 根本不分配。
理论 HBM 读写量约为 O(N·D)，与序列长度线性。

### 2.2 安装说明

5090 sm_120 需要从 FA2 官方预编译 wheel 安装（`cu13torch2.10` 变体）：

```bash
pip install flash-attn --no-build-isolation
# 或指定 prebuilt wheel:
# pip install flash-attn==2.x.x+cu130torch2.x  ...
```

**FA4 与 FA2 命名冲突**：镜像中 `flash-attn-4` 把 `flash_attn` namespace 下的 `cute/` 目录
作为 FA4 模块。若同时装 FA2 wheel，它会覆盖 `flash_attn` namespace；而 TE 2.17
`backends.py:169` 在模块加载时 `from flash_attn.cute.interface import ...`（期望 FA4 结构），
FA2 wheel 下该路径不存在，导致 TE import 崩溃。**两者的安装是互斥的**（见 §3.3）。

### 2.3 实测结果

| config | total_T | H×D | ms/step | tok/s | peak GiB |
|--------|--------:|----:|--------:|------:|--------:|
| [128, 96] | 224 | 4×64 | **0.559** | 400,631 | 0.002 |
| [512, 384] | 896 | 8×64 | **0.520** | 1,723,420 | 0.012 |
| [1024, 768, 512] | 2304 | 8×128 | **0.515** | 4,470,990 | 0.062 |
| [2048, 1536, 1024] | 4608 | 16×128 | **0.924** | 4,986,212 | 0.246 |

**特征**：tokens ×10（224→2304）时延迟从 0.559ms 降到 0.515ms——**规模越大效率越高**，
因为 kernel launch overhead 被更多计算均摊。tokens 再×2（2304→4608）时延迟从 0.515 升至
0.924ms（约 1.8×），而 tokens 增量 2×——与 O(N) 理论的"同等吞吐"基本吻合，显存同比 ×4。

---

## 3. 路线 B：TE cuDNN FusedAttention（THD）

### 3.1 接口与工作原理

```python
import transformer_engine.pytorch as te
from megatron.core.packed_seq_params import PackedSeqParams

dpa = te.DotProductAttention(
    num_attention_heads=H,
    kv_channels=D,
    attention_dropout=0.0,
    layer_number=1,
    attn_mask_type="padding_causal",
    qkv_format="thd",
)
packed_seq = PackedSeqParams(
    qkv_format="thd",
    cu_seqlens_q=cu_seqlens,
    cu_seqlens_kv=cu_seqlens,
    max_seqlen_q=max(lengths),
    max_seqlen_kv=max(lengths),
    total_tokens=sum(lengths),
)
output = dpa(q, k, v, packed_seq_params=packed_seq)
```

5090 sm_120 + cuDNN 9.25 满足 TE 源码（`utils.py:993-999`）的门槛（sm_120 + cuDNN ≥ 9.18.1）。
`tex.get_fused_attn_backend(THD_THD_THD, NVTE_PADDING_CAUSAL_MASK)` 返回 `F16_arbitrary_seqlen`，
走 cuDNN FusedAttention tiled 路径。

环境变量设置：`NVTE_FLASH_ATTN=0`（跳过 FA4 尝试，FA4 在 sm_120 有 CuTe varlen bug）。

### 3.2 FA4 安装冲突说明

镜像中已有 FA4 4.0.0b15，但其 `flash_attn.cute` namespace 下没有 `interface.py`（FA4 该版本
API 已重构）。TE 2.17 在 `backends.py:169` 无条件执行：

```python
from flash_attn.cute.interface import (
    flash_attn_func as flash_attn_func_v4, ...
)
```

这导致 TE import 失败（`ModuleNotFoundError: No module named 'flash_attn.cute.interface'`）。
解决方式：注入一个满足 import 的 stub 文件：

```bash
# stub 只需让 import 通过；NVTE_FLASH_ATTN=0 时 TE 不实际调用这些符号
cat > /usr/local/lib/python3.12/dist-packages/flash_attn/cute/interface.py << 'EOF'
flash_attn_func = None
flash_attn_varlen_func = None
def _validate_head_dims(*args, **kwargs): return True
EOF
```

### 3.3 两条路线互斥问题

| 状态 | FA2 可用 | TE cuDNN 可用 |
|------|:---:|:---:|
| 仅 FA4（镜像默认） | ❌ | ❌（stub 注入后 ✅） |
| FA2 wheel 覆盖 FA4 | ✅ | ❌（TE import 崩溃） |
| FA4 + stub | ❌（仍是 FA4 namespace） | ✅ |

**在同一个 Python 进程内两者互斥**，需要两个独立容器分别测试。

### 3.4 实测结果

| config | total_T | H×D | ms/step | tok/s | peak GiB |
|--------|--------:|----:|--------:|------:|--------:|
| [128, 96] | 224 | 4×64 | 1.020 | 219,636 | 0.002 |
| [512, 384] | 896 | 8×64 | 1.127 | 794,837 | 0.012 |
| [1024, 768, 512] | 2304 | 8×128 | **0.973** | 2,367,940 | 0.062 |
| [2048, 1536, 1024] | 4608 | 16×128 | **1.120** | 4,114,594 | 0.246 |

**特征**：小 config（224 tokens）延迟 1.02ms，大 config（4608 tokens）仍只有 1.12ms——cuDNN
FusedAttention tiled 路径在大 batch 时非常平稳，overhead 主要来自 kernel dispatch，不随序列
数量显著增长。显存使用与 FA2 几乎一致（同量级 packed 数据）。

---

## 4. 路线 C：SDPA（对照组）

### 4.1 接口与限制

```python
F.scaled_dot_product_attention(
    q.unsqueeze(0).transpose(1, 2),   # [1, H, T, D]
    k.unsqueeze(0).transpose(1, 2),
    v.unsqueeze(0).transpose(1, 2),
    is_causal=True,
)
```

SDPA 输入必须是 `[B, H, S, D]` padded 格式，**不接受 `cu_seqlens`**。实验中把 flat token 张量
直接传入（等效于把整个 `[T, H, D]` 视作单条超长序列），掩掉了边界。这是**语义错误的基线**——
实际 packed 训练不能用 SDPA 直接替代，否则样本间注意力串扰。

此处 SDPA 的作用是**下界参照**：它展示了没有任何 packing 优化的全 O(N²) attention 的延迟，
帮助量化两条 packed 路线节省了多少。

### 4.2 实测结果

| config | total_T | H×D | ms/step | tok/s | peak GiB |
|--------|--------:|----:|--------:|------:|--------:|
| [128, 96] | 224 | 4×64 | 0.802 | 279,243 | 0.002 |
| [512, 384] | 896 | 8×64 | 0.834 | 1,074,002 | 0.016 |
| [1024, 768, 512] | 2304 | 8×128 | 1.051 | 2,191,157 | 0.096 |
| [2048, 1536, 1024] | 4608 | 16×128 | 1.979 | 2,328,144 | 0.381 |

**特征**：tokens×2（2304→4608）延迟从 1.051ms 升至 1.979ms（1.88×），略低于理论 O(N²) 的 4×——
PyTorch SDPA 内部走 FlashAttention 路径（5090 sm_120 可用），所以延迟曲线接近 O(N)，但仍比
FA2 varlen 慢（无 cu_seqlens，整个 [T,H,D] 当一条长序列处理）。显存略高于 FA2（padding 数据
结构的额外分配）。

---

## 5. 三路汇总与 A100 对比

### 5.1 5090 三路对比

| config | total_T | fa2_varlen ms | te_cudnn ms | sdpa ms | fa2 vs sdpa | fa2 vs te |
|--------|--------:|:---:|:---:|:---:|:---:|:---:|
| [128, 96] | 224 | **0.559** | 1.020 | 0.802 | 1.4× 快 | 1.8× 快 |
| [512, 384] | 896 | **0.520** | 1.127 | 0.834 | 1.6× 快 | 2.2× 快 |
| [1024, 768, 512] | 2304 | **0.515** | 0.973 | 1.051 | 2.0× 快 | 1.9× 快 |
| [2048, 1536, 1024] | 4608 | **0.924** | 1.120 | 1.979 | 2.1× 快 | 1.2× 快 |

**FA2 varlen 在所有 config 上最快**，尤其在大 config 时与 SDPA 差距（2×）和与 TE 差距（1.2–2.2×）
最显著。TE cuDNN 性能稳定但有固定 dispatch overhead（~1ms），在小 config 时损失明显，大 config
时接近 FA2。

### 5.2 FA2 跨机器对比：A100 vs 5090

| config | total_T | A100 fa2 ms | 5090 fa2 ms | 5090/A100 加速比 |
|--------|--------:|------------:|------------:|:---:|
| [128, 96] | 224 | 0.466 | 0.559 | 0.83× |
| [512, 384] | 896 | 0.474 | 0.520 | 0.91× |
| [1024, 768, 512] | 2304 | 0.570 | 0.515 | **1.11×** |
| [2048, 1536, 1024] | 4608 | 1.778 | 0.924 | **1.92×** |

**小 config（224-896 tokens）：A100 略快**（kernel launch + shared memory 更优化的 HPC 卡特性）。
**大 config（2304-4608 tokens）：5090 明显更快**（sm_120 Blackwell 架构提升计算吞吐，大序列时
计算密集度更高，更能体现 ALU 速度差）。这是两块卡架构定位的体现：A100 擅长中小规模高效率，5090
在 token 量上来后计算密度更高。

### 5.3 TE 跨机器对比：A100 vs 5090

| config | total_T | A100 te ms（实为 Unfused）| 5090 te ms（cuDNN） | 实际差距 |
|--------|--------:|:---:|:---:|:---:|
| [128, 96] | 224 | 2.022 | 1.020 | 2.0× |
| [512, 384] | 896 | 3.454 | 1.127 | 3.1× |
| [1024, 768, 512] | 2304 | 11.264 | 0.973 | **11.6×** |
| [2048, 1536, 1024] | 4608 | 70.577 | 1.120 | **63×** |

这不是 A100 vs 5090 的算力差距，而是**两个完全不同的代码路径**：A100 走 UnfusedDotProductAttention
（O(N²) HBM 写回），5090 走 cuDNN FusedAttention tiled（近 O(N) HBM）。根因见
`docs/07-a100-te-backend-investigation-2026-08-09.md`。

---

## 6. 结论

### 6.1 5090 packed attention 首选路线

**FA2 varlen 是 5090 packed training 的首选**：最快、API 最简洁、与 Megatron `PackedSeqParams`
完全对齐。缺点是与 TE 的安装互斥（需要独立容器，或选择其一使用）。

**TE cuDNN THD 是备选**：5090 sm_120 + cuDNN 9.25 满足硬件门槛，语义正确，性能大 config 接近
FA2，适合已在 Megatron/TE 栈中且不想管理 FA2 安装冲突的场景。stub 注入解决 FA4 import 冲突是
临时方案——需要把 TE 升级到与 FA4 4.0.0b15 接口对齐的版本，或使用不含 FA4 的基础镜像。

**SDPA 不能用于 packed training**：无 cu_seqlens，无法隔离样本边界，语义错误。

### 6.2 A100 的结论

A100 sm_80 cuDNN 对 THD 全部返回 `No_Backend`，TE packed 走 UnfusedDotProductAttention。
**A100 唯一可用的 packed attention 是 FA2 varlen**，没有替代。对应分支为 `v8-a100`。

---

## 7. 后续

- **v8-a100 分支**：集成 FA2 varlen 替换 V7.5 块对角 mask 偏离，退休 #7。
- **v8-5090 分支**：选择 FA2 varlen 或 TE cuDNN THD，后者需解决 FA4 stub 问题（升级 TE 或换基础镜像）。
- **TE stub 长期方案**：确认 TE 2.18+ 是否原生支持 FA4 4.0.0b15 的接口，或等 FA4 补全 `cute/interface.py`。
