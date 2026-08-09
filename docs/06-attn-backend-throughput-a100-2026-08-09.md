# A100 Attention Backend 吞吐对比：TE cuDNN vs FA2 varlen（2026-08-09）

> 脚本：`scripts/06_attn_backend_throughput.py`
> 环境：`agentic-rl-infra-lab:te-cudnn-system-spike`，A100-SXM4-40GB sm_80，torch 2.11+cu130，bf16
> 测量：warmup=5，steps=50，每步独立 forward+backward，CUDA synchronize 后计时
> **TE/FA2 安装级冲突**：镜像预装 FA4（命名空间 `flash_attn`）；装入 FA2 wheel 后 FA2 覆盖该命名空间；TE 2.17 `backends.py:169` 在模块 load 时无条件 `from flash_attn.cute.interface import ...`（FA4 接口），找不到即崩。`NVTE_FLASH_ATTN=0` 不能阻止此 module-level import，无法规避。
>
> **顺序跑方案**（不需重建容器）：先跑 FA2 → `pip uninstall flash-attn -y`（overlayfs 恢复镜像层 FA4）→ 再跑 TE。`pip uninstall` 只移除容器可写层里的 FA2，底层镜像层的 FA4 重新暴露，TE import 恢复正常。两路结果写同一 JSONL，最后 `--compare` 合并打印。

---

## 根因：A100 TE 走的是 UnfusedDotProductAttention（源码确认）

通过 `NVTE_DEBUG=2` 确认，A100 上 TE 实际走的是 `UnfusedDotProductAttention`，不是 cuDNN FusedAttention。直接调 `tex.get_fused_attn_backend()` C++ 函数验证：

```
NVTE_PADDING_CAUSAL_MASK  THD_THD_THD  -> No_Backend
NVTE_CAUSAL_MASK          THD_THD_THD  -> No_Backend
NVTE_NO_MASK              THD_THD_THD  -> No_Backend
NVTE_PADDING_MASK         THD_THD_THD  -> No_Backend
NVTE_CAUSAL_MASK          BSHD         -> F16_arbitrary_seqlen  ✓
```

**A100 sm_80 上 cuDNN 根本不支持 THD（packed）格式**，任何 mask 类型都返回 `No_Backend`，TE 回退到 `UnfusedDotProductAttention`。`UnfusedDotProductAttention` 把完整 N×N 注意力矩阵写回 HBM 再读回（O(N²) HBM 访问），这就是长序列性能断崖的真实原因。

**5090 sm_120 上为何 TE 更快**：源码 `utils.py:994-999` 有明确检查——`sm_120 + cuDNN < 9.18.1` 时禁用 THD FusedAttention，隐含 `sm_120 + cuDNN >= 9.18.1` 时 THD 才被支持。5090 环境 cuDNN=9.25.0 满足条件，故 5090 TE 走 cuDNN FusedAttention（tiled，近似 O(N) HBM），A100 不满足，走 Unfused。

**结论：A100 上 TE 测 packed attention 没有意义**，cuDNN 根本不支持 THD，永远是 Unfused。旧实验数据（4.7×–40×）反映的是 FA2 vs Unfused，不是 FA2 vs cuDNN FusedAttention。

---

## 结果

**FA2 数据（有效，无架构限制问题）：**

| config (lengths / H / D) | backend | ms/step | tok/s | peak GiB |
|:-------------------------|:--------|--------:|------:|---------:|
| [128, 96] H=4 D=64 | fa2_varlen | 0.466 | 480,470 | 0.002 |
| [512, 384] H=8 D=64 | fa2_varlen | 0.474 | 1,892,062 | 0.012 |
| [1024, 768, 512] H=8 D=128 | fa2_varlen | 0.570 | 4,041,178 | 0.062 |
| [2048, 1536, 1024] H=16 D=128 | fa2_varlen | 1.778 | 2,591,330 | 0.246 |

**TE 数据（A100 实为 UnfusedDotProductAttention，供参考）：**

| config (lengths / H / D) | backend | ms/step | tok/s | peak GiB |
|:-------------------------|:--------|--------:|------:|---------:|
| [128, 96] H=4 D=64 | te_unfused | 2.022 | 110,802 | 0.018 |
| [512, 384] H=8 D=64 | te_unfused | 3.454 | 259,433 | 0.048 |
| [1024, 768, 512] H=8 D=128 | te_unfused | 11.264 | 204,540 | 0.207 |
| [2048, 1536, 1024] H=16 D=128 | te_unfused | 70.577 | 65,290 | 1.340 |

tokens 翻倍（2304→4608）TE 时间 11.3ms→70.6ms = 6.2×（超过纯 O(N²) 的 4×），确认是 Unfused 的 HBM round-trip 特征。

---

## 关键结论

**A100 (sm_80) 上唯一有效的 packed attention 后端是 FA2 varlen。**

TE cuDNN 在 A100 上不支持 THD 格式，所有 packed 序列场景都会落回 Unfused（O(N²)），比 FA2 慢 4.7×–40×（差距随序列长度急剧扩大）。

| 后端 | A100 packed 支持 | 机制 | 长序列趋势 |
|------|:---:|---|---|
| FA2 varlen | ✅ | IO-aware tiled，O(N) HBM reads | 近线性（×2 tokens → ×3.1 time）|
| TE cuDNN | ❌（回退 Unfused）| 完整 N×N 矩阵写 HBM | O(N²)（×2 tokens → ×6.2 time）|

**5090 TE cuDNN 支持 THD**（cuDNN>=9.18.1 时），但 FA2 仍快 1.9×，且 FA2 显存更低（10%–30%）。

---

## 局限

- 只测 attention 层，不含 FFN/LayerNorm 等——端到端吞吐受全模型影响，attention 加速不等比转化。
- 两路在不同时刻运行（FA4/FA2 互斥），GPU 状态一致（40GB 全空）。
