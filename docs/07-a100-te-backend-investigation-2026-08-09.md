# A100 TE 后端实验报告：cuDNN THD 支持调查（2026-08-09）

> 机器：A100-SXM4-40GB，sm_80，cuDNN 9.25.0，TE 2.17.0，torch 2.11+cu130
> 触发原因：吞吐对比数据异常——A100 TE [1024,768,512] 耗时 10.8ms，5090 TE 同配置 0.97ms，A100 反而慢 11×

---

## 1. 现象与疑问

`06-attn-backend-throughput-a100-2026-08-09.md` 中的初版数据：

| config | 机器 | backend | ms/step |
|--------|------|---------|--------:|
| [1024,768,512] H=8 D=128 | A100 sm_80 | te_cudnn | 10.839 |
| [1024,768,512] H=8 D=128 | 5090 sm_120 | te_cudnn | 0.970 |
| [2048,1536,1024] H=16 D=128 | A100 | te_cudnn | 70.744 |

两点异常：
1. A100 比 5090 慢 11×，但 A100 是 HPC 专用卡、5090 是消费卡，不可能慢这么多。
2. tokens 翻倍（2304→4608），A100 TE 时间 10.8ms→70.7ms = **6.2×**——超过纯 O(N²) 的 4×，是额外 HBM round-trip 的特征，不符合 cuDNN FusedAttention tiled 路径。

---

## 2. 诊断过程

### 2.1 用 NVTE_DEBUG=2 确认实际 backend

```bash
NVTE_DEBUG=1 NVTE_DEBUG_LEVEL=2 NVTE_FLASH_ATTN=0 NVTE_FUSED_ATTN=1 \
  python te_debug.py   # DotProductAttention, thd, [1024,768,512]
```

输出：

```
[DEBUG]: Disabling FusedAttention as no backend supports the provided input
[DEBUG]: Available backends = {FlashAttention=False, FusedAttention=False, UnfusedDotProductAttention=True}
[INFO ]: Running with UnfusedDotProductAttention backend
```

**A100 上跑的是 `UnfusedDotProductAttention`，不是 cuDNN FusedAttention。** 环境变量设置正确，FA4 正常被排除，但 FusedAttention 也被排除——不是 env var 问题，是 cuDNN C++ 层面拒绝了这组参数。

### 2.2 直接调 C++ 函数确认根因

`tex.get_fused_attn_backend()` 是 cuDNN 后端选择的 C++ 入口。对 THD 格式枚举所有 mask 类型：

```python
import transformer_engine.pytorch
import transformer_engine_torch as tex
import transformer_engine.pytorch.cpp_extensions.fused_attn as fa_ext

configs = [
    ("NVTE_PADDING_CAUSAL_MASK", tex.NVTE_QKV_Layout.NVTE_THD_THD_THD),
    ("NVTE_CAUSAL_MASK",         tex.NVTE_QKV_Layout.NVTE_THD_THD_THD),
    ("NVTE_NO_MASK",             tex.NVTE_QKV_Layout.NVTE_THD_THD_THD),
    ("NVTE_PADDING_MASK",        tex.NVTE_QKV_Layout.NVTE_THD_THD_THD),
    ("NVTE_CAUSAL_MASK",         tex.NVTE_QKV_Layout.NVTE_BSHD_BSHD_BSHD),  # 对照
]
```

结果（A100 sm_80，cuDNN 9.25.0）：

```
NVTE_PADDING_CAUSAL_MASK  THD_THD_THD  window=(-1, 0)    -> No_Backend
NVTE_CAUSAL_MASK          THD_THD_THD  window=(-1, 0)    -> No_Backend
NVTE_NO_MASK              THD_THD_THD  window=(-1, -1)   -> No_Backend
NVTE_PADDING_MASK         THD_THD_THD  window=(-1, -1)   -> No_Backend
NVTE_CAUSAL_MASK          BSHD         window=(-1, 0)    -> F16_arbitrary_seqlen  ✓
```

**结论：A100 sm_80 的 cuDNN 对 THD（packed）格式全部返回 `No_Backend`，任何 mask 类型都不支持。**  
BSHD（padded batch）格式则正常返回 cuDNN 子后端 `F16_arbitrary_seqlen`。

### 2.3 源码确认：THD 支持的硬件门槛

TE 2.17 `attention/dot_product_attention/utils.py` 第 993–999 行：

```python
if device_compute_capability == (12, 0):
    if cudnn_version < (9, 18, 1):
        logger.debug("Disabling FusedAttention as qkv_format = thd is"
                     " not supported for compute capability = sm120 and cuDNN version < 9.18.1")
        use_fused_attention = False
    elif qkv_layout in {"t3hd", "th3d"}:
        ...
        use_fused_attention = False
```

这段代码的含义：**sm_120 + cuDNN < 9.18.1 时明确禁用 THD FusedAttention**——反推，sm_120 + cuDNN >= 9.18.1 才启用。sm_80（A100）不在这段逻辑里，说明 THD 支持在 cuDNN C++ 层对 sm_80 根本没有实现，不是 Python filter 可以绕过的。

5090 环境 cuDNN=9.25.0 满足门槛，`tex.get_fused_attn_backend()` 对 THD 返回 `F16_arbitrary_seqlen`，所以 5090 TE 能走 cuDNN FusedAttention tiled 路径。

---

## 3. 两台机器的完整 backend 对比

| 机器 | sm | cuDNN | THD → cuDNN | 实际走的路径 | HBM 特征 |
|------|-----|-------|:-----------:|------------|---------|
| A100 | 80 | 9.25 | ❌ No_Backend | UnfusedDotProductAttention | O(N²) 写回全矩阵 |
| 5090 | 120 | 9.25 | ✅ F16_arb | cuDNN FusedAttention (tiled) | 近 O(N) |

这解释了所有异常数据：
- A100 TE 10.8ms vs 5090 TE 0.97ms：前者是 Unfused，后者是 cuDNN FusedAttention
- tokens×2 → time×6.2（超过 O(N²) 的 4×）：Unfused 除了 N² scores 还有 softmax 中间矩阵写 HBM 的额外开销
- `06-attn-backend-throughput` 旧标题 "te_cudnn" 命名误导——A100 那组实为 te_unfused

---

## 4. 修正后的 A100 数据

FA2 数据有效（无架构限制），TE 数据重标为 `te_unfused`：

| config | backend | ms/step | tok/s | 说明 |
|--------|---------|--------:|------:|------|
| [128, 96] H=4 D=64 | fa2_varlen | 0.466 | 480,470 | ✅ 有效 |
| [512, 384] H=8 D=64 | fa2_varlen | 0.474 | 1,892,062 | ✅ 有效 |
| [1024, 768, 512] H=8 D=128 | fa2_varlen | 0.570 | 4,041,178 | ✅ 有效 |
| [2048, 1536, 1024] H=16 D=128 | fa2_varlen | 1.778 | 2,591,330 | ✅ 有效 |
| [128, 96] H=4 D=64 | te_unfused | 2.022 | 110,802 | ⚠️ 非 cuDNN |
| [512, 384] H=8 D=64 | te_unfused | 3.454 | 259,433 | ⚠️ 非 cuDNN |
| [1024, 768, 512] H=8 D=128 | te_unfused | 11.264 | 204,540 | ⚠️ 非 cuDNN |
| [2048, 1536, 1024] H=16 D=128 | te_unfused | 70.577 | 65,290 | ⚠️ 非 cuDNN |

FA2 vs 实际 te_unfused 的差距（4.7×–40×）反映的是 FA2 vs Unfused，不是 FA2 vs cuDNN。

---

## 5. 影响与结论

### 5.1 A100 packed attention 后端选择

**A100 上唯一正确的 packed attention 后端是 FA2 varlen。**

TE + BSHD 可以走 cuDNN FusedAttention，但 BSHD 是 padded 格式，需要 padding 到 max_seqlen，packing 的计算节省完全丢失。

| 后端 | A100 packed 语义 | A100 性能 |
|------|:---:|------|
| FA2 varlen (cu_seqlens) | ✅ 真 packed | IO-aware O(N) HBM，快 |
| TE + THD | ✅ 语义正确 | ⚠️ 实为 UnfusedDotProductAttention，O(N²) HBM |
| TE + BSHD | ❌ 需 padding | cuDNN FusedAttention，但 packing 收益丢失 |

### 5.2 对 03-blackwell-megatron-packing-decision §5.2 的更正

原文称"TE 的 cuDNN backend 支持 packed thd layout 与 cu_seqlens……sm80+ 架构支持"——这个说法对 5090 sm_120 成立，对 A100 sm_80 **不成立**。正确描述：cuDNN THD 支持门槛是 **sm_120 + cuDNN >= 9.18.1**，A100 cuDNN 对 THD 全部返回 No_Backend。

### 5.3 v8-a100 分支方向不变

v8-a100 分支用 FA2 varlen 替换块对角 mask 偏离 #1+#7 的决策是正确的。A100 TE 无法走 packed cuDNN 路径，FA2 varlen 是唯一选择。

---

## 6. 受影响文档

| 文档 | 改动 |
|------|------|
| `06-attn-backend-throughput-a100-2026-08-09.md` | 全量重写，标注 TE 数据为 te_unfused，说明根因 |
| `04-flash-attn-blackwell-recheck-plan.md` | 决策表更新 FA2 首选理由 |
| `03-blackwell-megatron-packing-decision.md` | §5.2 增加 A100 cuDNN 不支持 THD 的更正 |
| `04-packed-attention.md` | §"为什么 packed 会节省计算" 增加 A100 的硬件说明 |
| `scripts/06_attn_backend_throughput.py` | run_te() 注释说明 A100 回退 Unfused 的原因 |
| `scripts/06b_attn_backend_parity.py` | 同上 |
