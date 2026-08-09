"""三路 attention 后端数值等价验证：TE cuDNN vs FA2 varlen vs SDPA。

用法：
  # Step 1: FA2 + SDPA（同进程，装 FA2 wheel）
  python scripts/06b_attn_backend_parity.py --backends fa2,sdpa \\
    --lengths 128,96 --output /tmp/parity.pt

  # Step 2: TE cuDNN（独立进程，不装 FA2 wheel）
  NVTE_FLASH_ATTN=0 python scripts/06b_attn_backend_parity.py --backends te \\
    --lengths 128,96 --output /tmp/parity.pt

  # Step 3: 对比
  python scripts/06b_attn_backend_parity.py --compare --output /tmp/parity.pt

三路使用完全相同的 q/k/v（固定 seed），对比 forward 输出和 q/k/v grad。
seed 存在输出文件里，不同进程跑的结果可以准确对比。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--backends", default=None,
                   help="逗号分隔，可选 te/fa2/fa4/sdpa，例如 fa4,fa2,sdpa")
    p.add_argument("--compare", action="store_true")
    p.add_argument("--lengths", default="128,96")
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--head-dim", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=str, required=True)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="fp32",
                   help="fp32 = 数学精确对比；bf16 = 实际运行精度")
    return p.parse_args()


def _make_qkv(lengths, heads, head_dim, device, dtype, seed):
    total = sum(lengths)
    torch.manual_seed(seed)
    return [
        torch.randn(total, heads, head_dim, device=device, dtype=dtype,
                    requires_grad=True)
        for _ in range(3)
    ]


def run_fa2(lengths, heads, head_dim, device, dtype, seed) -> dict:
    from flash_attn import flash_attn_varlen_func
    q, k, v = _make_qkv(lengths, heads, head_dim, device, dtype, seed)
    offsets = [0]
    for l in lengths:
        offsets.append(offsets[-1] + l)
    cu = torch.tensor(offsets, device=device, dtype=torch.int32)
    out = flash_attn_varlen_func(q, k, v,
                                 cu_seqlens_q=cu, cu_seqlens_k=cu,
                                 max_seqlen_q=max(lengths), max_seqlen_k=max(lengths),
                                 causal=True)
    out.float().sum().backward()
    return {"out": out.detach().float(),
            "q_grad": q.grad.float(), "k_grad": k.grad.float(), "v_grad": v.grad.float()}


def run_sdpa(lengths, heads, head_dim, device, dtype, seed) -> dict:
    import torch.nn.functional as F
    q_flat, k_flat, v_flat = _make_qkv(lengths, heads, head_dim, device, dtype, seed)
    B, H, D = len(lengths), heads, head_dim
    max_s = max(lengths)
    # pack flat [T,H,D] → padded [B,H,S,D]
    q_pad = q_flat.new_zeros(B, max_s, H, D)
    k_pad = k_flat.new_zeros(B, max_s, H, D)
    v_pad = v_flat.new_zeros(B, max_s, H, D)
    starts = [sum(lengths[:i]) for i in range(B)]
    for i, (s, l) in enumerate(zip(starts, lengths)):
        q_pad[i, :l] = q_flat[s:s+l]
        k_pad[i, :l] = k_flat[s:s+l]
        v_pad[i, :l] = v_flat[s:s+l]
    q_b = q_pad.transpose(1, 2).detach().clone().requires_grad_(True)  # [B,H,S,D]
    k_b = k_pad.transpose(1, 2).detach().clone().requires_grad_(True)
    v_b = v_pad.transpose(1, 2).detach().clone().requires_grad_(True)

    # 显式指定后端：math = 纯 PyTorch O(N²)，无任何 flash 依赖，保证梯度正确
    # （默认 SDPA 在装了 FA2 的环境里可能 dispatch 到 FA2 hook 导致梯度丢失）
    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
        out_b = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True)

    out_b.float().sum().backward()
    # 拆回 flat [T,H,D]
    out_flat = torch.cat([out_b.transpose(1, 2)[i, :l] for i, l in enumerate(lengths)]).detach().float()
    q_grad = torch.cat([q_b.grad.transpose(1, 2)[i, :l] for i, l in enumerate(lengths)]).float()
    k_grad = torch.cat([k_b.grad.transpose(1, 2)[i, :l] for i, l in enumerate(lengths)]).float()
    v_grad = torch.cat([v_b.grad.transpose(1, 2)[i, :l] for i, l in enumerate(lengths)]).float()
    return {"out": out_flat, "q_grad": q_grad, "k_grad": k_grad, "v_grad": v_grad}


def run_fa4(lengths, heads, head_dim, device, dtype, seed) -> dict:
    # FA4 (flash-attn-4 b25) varlen 入口在 flash_attn.cute，分离 q/k/v，只吃 bf16。
    # 与 TE 一样：fp32 模式下先转 bf16 跑再比较，保证与 reference 的输入语义一致。
    from flash_attn.cute import flash_attn_varlen_func as fa4_varlen
    q, k, v = _make_qkv(lengths, heads, head_dim, device, dtype, seed)
    offsets = [0]
    for l in lengths:
        offsets.append(offsets[-1] + l)
    cu = torch.tensor(offsets, device=device, dtype=torch.int32)
    q_f = q.to(torch.bfloat16).detach().requires_grad_(True)
    k_f = k.to(torch.bfloat16).detach().requires_grad_(True)
    v_f = v.to(torch.bfloat16).detach().requires_grad_(True)
    out = fa4_varlen(q_f, k_f, v_f,
                     cu_seqlens_q=cu, cu_seqlens_k=cu,
                     max_seqlen_q=max(lengths), max_seqlen_k=max(lengths),
                     causal=True)
    out = out[0] if isinstance(out, tuple) else out  # return_lse 时为 (out, lse)
    out.float().sum().backward()
    return {"out": out.detach().float(),
            "q_grad": q_f.grad.float(), "k_grad": k_f.grad.float(), "v_grad": v_f.grad.float()}


def run_te(lengths, heads, head_dim, device, dtype, seed) -> dict:
    import os
    # A100 (sm_80) 上 TE cuDNN 不支持 THD 格式，回退到 UnfusedDotProductAttention（O(N²)）。
    # sm_120 (5090) + cuDNN>=9.18.1 才支持 THD。NVTE_FLASH_ATTN=0 避免 FA4 被选（有 CuTe bug）。
    os.environ.setdefault("NVTE_FLASH_ATTN", "0")
    os.environ.setdefault("NVTE_FUSED_ATTN", "1")
    import transformer_engine.pytorch as te
    from megatron.core.packed_seq_params import PackedSeqParams
    q, k, v = _make_qkv(lengths, heads, head_dim, device, dtype, seed)
    offsets = [0]
    for l in lengths:
        offsets.append(offsets[-1] + l)
    cu = torch.tensor(offsets, device=device, dtype=torch.int32)
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu, cu_seqlens_kv=cu,
        max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths),
        total_tokens=sum(lengths),
    )
    attn = te.DotProductAttention(
        num_attention_heads=heads, kv_channels=head_dim,
        attention_dropout=0.0, qkv_format="thd",
        attn_mask_type="padding_causal",
    ).to(device).train()
    # TE 只支持 bf16，fp32 模式时先转换再比较
    q_te = q.to(torch.bfloat16).detach().requires_grad_(True)
    k_te = k.to(torch.bfloat16).detach().requires_grad_(True)
    v_te = v.to(torch.bfloat16).detach().requires_grad_(True)
    out = attn(q_te, k_te, v_te,
               qkv_format=packed.qkv_format,
               cu_seqlens_q=packed.cu_seqlens_q,
               cu_seqlens_kv=packed.cu_seqlens_kv,
               max_seqlen_q=packed.max_seqlen_q,
               max_seqlen_kv=packed.max_seqlen_kv)
    # TE thd 格式输出 [T, H*D]
    out.float().sum().backward()
    # reshape 为 [T, H, D] 仅用于比较（不参与梯度）
    out_thd = out.detach().view(sum(lengths), heads, head_dim).float()
    q_grad = q_te.grad.float()
    if not torch.isfinite(q_grad).all():
        print("  WARNING: q_grad 含 inf/nan，TE backward 可能异常")
    return {"out": out_thd,
            "q_grad": q_grad, "k_grad": k_te.grad.float(), "v_grad": v_te.grad.float()}


def _stats(a: torch.Tensor, b: torch.Tensor, name: str) -> None:
    diff = (a - b).abs()
    rel = diff / (b.abs().clamp(min=1e-6))
    cos = torch.nn.functional.cosine_similarity(
        a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)
    ).item()
    print(f"  {name:12s}  max_abs={diff.max():.3e}  mean_abs={diff.mean():.3e}"
          f"  rel_L2={rel.norm()/b.norm():.3e}  cosine={cos:.8f}")


def compare(path: str) -> None:
    data: dict = torch.load(path, weights_only=True)
    backends = list(data.keys())
    print(f"\n已有后端：{backends}")
    pairs = [("fa2_varlen", "sdpa"), ("fa2_varlen", "te_cudnn"), ("sdpa", "te_cudnn"),
             ("fa4_varlen", "sdpa"), ("fa4_varlen", "fa2_varlen"), ("fa4_varlen", "te_cudnn")]
    for a, b in pairs:
        if a not in data or b not in data:
            continue
        print(f"\n── {a} vs {b} ──")
        for key in ["out", "q_grad", "k_grad", "v_grad"]:
            _stats(data[a][key], data[b][key], key)


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)

    if args.compare:
        compare(args.output)
        return

    device = torch.device("cuda")
    lengths = [int(x) for x in args.lengths.split(",")]
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    cap = torch.cuda.get_device_capability()
    print(f"gpu={torch.cuda.get_device_name()} (sm_{cap[0]}{cap[1]})  "
          f"dtype={args.dtype}  lengths={lengths}  seed={args.seed}")

    existing: dict = {}
    if out_path.exists():
        existing = torch.load(out_path, weights_only=True)

    runners = {"fa2": run_fa2, "fa4": run_fa4, "sdpa": run_sdpa, "te": run_te}
    name_map = {"fa2": "fa2_varlen", "fa4": "fa4_varlen", "sdpa": "sdpa", "te": "te_cudnn"}

    for backend in args.backends.split(","):
        backend = backend.strip()
        key = name_map[backend]
        print(f"running {backend} ...", flush=True)
        result = runners[backend](lengths, args.heads, args.head_dim, device, dtype, args.seed)
        existing[key] = result
        print(f"  out shape={result['out'].shape}  "
              f"out_norm={result['out'].norm():.4f}  "
              f"q_grad_norm={result['q_grad'].norm():.4f}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(existing, out_path)
    print(f"结果写入 {out_path}")


if __name__ == "__main__":
    main()
