# TE cuDNN FusedAttention THD backward bug on sm_120 (RTX 5090)

> 自包含调查归档。2026-08-09，bench5090（`ssh root@223.109.239.36 -p 15016`）。
> 上游 issue：[NVIDIA/TransformerEngine#3333](https://github.com/NVIDIA/TransformerEngine/issues/3333)
> 完整分析写在 [`docs/04-flash-attn-blackwell-recheck-plan.md`](../../04-flash-attn-blackwell-recheck-plan.md) §3b.4。

---

## 一句话结论

RTX 5090（sm_120）上，TE `DotProductAttention(qkv_format="thd")` 走 **cuDNN FusedAttention** 后端时 **backward 梯度错误**（forward 正确）；换 **UnfusedDotProductAttention** 后端同输入梯度即正确。与 packing、序列条数、长度是否 128 倍数、`cu_seqlens_padded`、CP **均无关**——单条序列即可复现。

## 决定性证据（只换后端，同脚本同输入）

| 后端 | `[128]` 单条 | `[128,96]` packed |
|---|---|---|
| **cuDNN FusedAttention** | ❌ q_grad_cos=0.44 | ❌ q_grad_cos=0.03, norm=2e10 |
| **UnfusedDotProductAttention** | ✅ q_grad_cos=1.0000 | ✅ q_grad_cos=1.0000 |

forward 两后端 out_cos 均 ≈ 1.0。

## 环境

TE 2.17.0 / torch 2.11.0+cu130 / cuDNN 9.25.0.15 / CUDA 13.0.1 / driver 595.84 / RTX 5090 sm_120。
镜像 `agentic-rl-infra-lab:te-cudnn-system-spike`。

## Workaround

`NVTE_FUSED_ATTN=0 NVTE_FLASH_ATTN=0` 强制 Unfused，梯度正确（O(N²) 慢）。5090 真实训练首选仍是 FA2 varlen。

---

## 文件

| 文件 | 说明 |
|---|---|
| [`issue-draft.md`](issue-draft.md) | 提交到 TE#3333 的 issue 正文存档 |
| [`repro/minimal_repro.py`](repro/minimal_repro.py) | **最小复现**（issue 所用，纯 TE 无 megatron，含版本打印） |
| [`repro/01_two_loss_vs_ref.py`](repro/01_two_loss_vs_ref.py) | 两种 loss × TE vs 手写 per-seq ref：确立"backward 崩、forward 对" |
| [`repro/02_by_seq_norm.py`](repro/02_by_seq_norm.py) | 按 mask + 分序列 token 段看 grad norm（早期"分序列"观察） |
| [`repro/03_padded_params.py`](repro/03_padded_params.py) | 排除假设：显式传 `cu_seqlens_padded` 无变化 |
| [`repro/04_len_scan_128.py`](repro/04_len_scan_128.py) | 排除假设：128 倍数长度扫描，全 BAD |
| [`repro/05_single_vs_packed.py`](repro/05_single_vs_packed.py) | 排除假设：单条序列（无 packing）也 BAD |
| [`repro/06_fused_vs_unfused.py`](repro/06_fused_vs_unfused.py) | **决定性对照**：Fused BAD / Unfused OK |

## 如何复现

在 bench5090 上，把 repro 目录挂进 `te-cudnn-system-spike` 镜像跑：

```bash
REPO=/root/agentic-rl-infra-lab
# 最小复现——cuDNN Fused（应全 BAD）
docker run --rm --gpus all -v $REPO:/w -w /w agentic-rl-infra-lab:te-cudnn-system-spike \
  bash -c "NVTE_FLASH_ATTN=0 python docs/investigations/te-sm120-cudnn-bwd/repro/minimal_repro.py"
# 决定性对照——Unfused（应全 OK）
docker run --rm --gpus all -v $REPO:/w -w /w agentic-rl-infra-lab:te-cudnn-system-spike \
  bash -c "NVTE_FUSED_ATTN=0 NVTE_FLASH_ATTN=0 python docs/investigations/te-sm120-cudnn-bwd/repro/06_fused_vs_unfused.py"
```

> 注：这些脚本 import `transformer_engine`，只能在装了 TE 的镜像里跑，本地 Mac 跑不了。

## 剩余待办

- A100（sm_80）实例已释放，未能交叉确认是否 sm_120 专属——已在 issue 中说明，若 maintainer 需要可另租 sm_80 补验。
- 可按 issue 反馈补跑其他 head_dim / dtype(fp16) / `attn_mask_type` 配置。
