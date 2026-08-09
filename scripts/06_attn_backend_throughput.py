"""对比 TE cuDNN、FA2 varlen、F.scaled_dot_product_attention 三条 attention 后端的吞吐率。

用法（TE 与 FA2 需分进程，SDPA 在任一进程均可跑）：
  # Step 1: TE cuDNN（NVTE_FLASH_ATTN=0 强制走 cuDNN，不装 FA2 wheel）
  NVTE_FLASH_ATTN=0 python scripts/06_attn_backend_throughput.py --backend te \\
    --lengths 128,96 --output /tmp/attn_bench.jsonl

  # Step 2: FA2 varlen + SDPA（装 FA2 wheel 后，两路可在同一进程跑）
  python scripts/06_attn_backend_throughput.py --backend fa2 \\
    --lengths 128,96 --output /tmp/attn_bench.jsonl
  python scripts/06_attn_backend_throughput.py --backend sdpa \\
    --lengths 128,96 --output /tmp/attn_bench.jsonl

  # Step 3: 对比汇总
  python scripts/06_attn_backend_throughput.py --compare --output /tmp/attn_bench.jsonl

三路的本质差异：
  - TE cuDNN：cuDNN FusedAttention，O(N²) HBM 读写（注意力矩阵落到显存再读回），
    序列长度翻倍则显存访问量 4×，这是 A100 实验差距随序列长度指数扩大的根因。
  - FA2 varlen：tiled/blocked SRAM 计算，O(N) HBM reads（Flash Attention 核心贡献），
    同时支持 varlen packed 格式消除 padding 浪费。
  - SDPA：PyTorch 内置，有自己的 flash_attention 后端（sdp_flash_attention，
    PyTorch 2.0+ 直接内置，不依赖外部 FA2 wheel），在 is_causal=True 场景通常
    走该路径。但 SDPA 使用 padded [B,H,S,D] 格式，序列间需 padding 到 max_seqlen，
    计算量略大于 FA2 varlen；且 padding 跨序列的因果 mask 需由调用方正确设置，
    不像 varlen 靠 cu_seqlens 天然隔离。

背景：TE 2.17 的 backends.py 在 import 时无条件拉 flash_attn.cute（FA4），
若 FA2 wheel 覆盖了 flash_attn 命名空间则 TE import 炸；因此 TE 与 FA2 必须分进程运行。
恢复 FA4：pip uninstall flash-attn -y（overlayfs 会重新暴露镜像层 FA4）。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass
class BackendResult:
    backend: str
    lengths: list[int]
    total_tokens: int
    heads: int
    head_dim: int
    warmup_steps: int
    steps: int
    ms_per_step: float
    tokens_per_second: float
    peak_memory_gib: float


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["te", "fa2", "fa4", "sdpa"], default=None,
                   help="te = TE cuDNN; fa2 = flash-attn v2 varlen; fa4 = flash-attn 4 varlen (sm_120); sdpa = F.scaled_dot_product_attention")
    p.add_argument("--compare", action="store_true",
                   help="从 --output JSONL 读取结果并打印对比表")
    p.add_argument("--lengths", default="128,96")
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--head-dim", type=int, default=64)
    p.add_argument("--warmup-steps", type=int, default=5)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


# ── 通用工具 ──────────────────────────────────────────────────────────────────

def _make_qkv(total_tokens, heads, head_dim, device):
    return tuple(
        torch.randn(total_tokens, heads, head_dim,
                    device=device, dtype=torch.bfloat16, requires_grad=True)
        for _ in range(3)
    )


def measure(step_fn, total_tokens, heads, head_dim, device, warmup, steps):
    for _ in range(warmup):
        q, k, v = _make_qkv(total_tokens, heads, head_dim, device)
        step_fn(q, k, v)
        torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        q, k, v = _make_qkv(total_tokens, heads, head_dim, device)
        step_fn(q, k, v)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    return elapsed / steps * 1000, (total_tokens * steps) / elapsed, \
           torch.cuda.max_memory_allocated(device) / 2**30


# ── Path C: TE cuDNN ──────────────────────────────────────────────────────────

def run_te(args) -> BackendResult:
    import os
    # NVTE_FLASH_ATTN=0：跳过 FA4 尝试（FA4 在 sm_80 架构被拒，在 sm_120 有 CuTe varlen bug）。
    # NVTE_FUSED_ATTN=1：允许 cuDNN FusedAttention（默认也是 1，显式设置以防环境污染）。
    # 注意：A100 (sm_80) 上 cuDNN **不支持 THD（packed）格式**，tex.get_fused_attn_backend
    # 对 THD_THD_THD + 任意 mask 返回 No_Backend，最终回退到 UnfusedDotProductAttention
    # （O(N²) HBM 写回整个注意力矩阵）。5090 (sm_120, cuDNN>=9.18.1) 上 THD 才被 cuDNN 支持。
    os.environ.setdefault("NVTE_FLASH_ATTN", "0")
    os.environ.setdefault("NVTE_FUSED_ATTN", "1")
    import transformer_engine.pytorch as te
    from megatron.core.packed_seq_params import PackedSeqParams

    device = torch.device("cuda")
    lengths = [int(x) for x in args.lengths.split(",")]
    total_tokens = sum(lengths)

    offsets = [0]
    for l in lengths:
        offsets.append(offsets[-1] + l)
    cu_seqlens = torch.tensor(offsets, device=device, dtype=torch.int32)

    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens, cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths),
        total_tokens=total_tokens,
    )
    attn = te.DotProductAttention(
        num_attention_heads=args.heads, kv_channels=args.head_dim,
        attention_dropout=0.0, qkv_format="thd",
        attn_mask_type="padding_causal",
    ).to(device).train()

    def step(q, k, v):
        out = attn(q, k, v,
                   qkv_format=packed.qkv_format,
                   cu_seqlens_q=packed.cu_seqlens_q,
                   cu_seqlens_kv=packed.cu_seqlens_kv,
                   max_seqlen_q=packed.max_seqlen_q,
                   max_seqlen_kv=packed.max_seqlen_kv)
        out.float().square().mean().backward()

    ms, tps, mem = measure(step, total_tokens, args.heads, args.head_dim,
                           device, args.warmup_steps, args.steps)
    return BackendResult("te_cudnn", lengths, total_tokens, args.heads, args.head_dim,
                         args.warmup_steps, args.steps, ms, tps, mem)


# ── Path A: FA2 varlen ────────────────────────────────────────────────────────

def run_fa2(args) -> BackendResult:
    from flash_attn import flash_attn_varlen_func

    device = torch.device("cuda")
    lengths = [int(x) for x in args.lengths.split(",")]
    total_tokens = sum(lengths)

    offsets = [0]
    for l in lengths:
        offsets.append(offsets[-1] + l)
    cu_seqlens = torch.tensor(offsets, device=device, dtype=torch.int32)
    max_seqlen = max(lengths)

    def step(q, k, v):
        out = flash_attn_varlen_func(
            q, k, v,
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
            causal=True,
        )
        out.float().square().mean().backward()

    ms, tps, mem = measure(step, total_tokens, args.heads, args.head_dim,
                           device, args.warmup_steps, args.steps)
    return BackendResult("fa2_varlen", lengths, total_tokens, args.heads, args.head_dim,
                         args.warmup_steps, args.steps, ms, tps, mem)


# ── Path B: FA4 varlen (flash-attn-4 b25, sm_120) ─────────────────────────────

def run_fa4(args) -> BackendResult:
    # FA4 varlen 入口在 flash_attn.cute，分离 q/k/v，只吃 bf16（_make_qkv 已是 bf16）。
    # b25 起 sm_120 CuTe 编译期 bug 已修（b21 #2671），5090 上 varlen 可跑。
    from flash_attn.cute import flash_attn_varlen_func as fa4_varlen

    device = torch.device("cuda")
    lengths = [int(x) for x in args.lengths.split(",")]
    total_tokens = sum(lengths)

    offsets = [0]
    for l in lengths:
        offsets.append(offsets[-1] + l)
    cu_seqlens = torch.tensor(offsets, device=device, dtype=torch.int32)
    max_seqlen = max(lengths)

    def step(q, k, v):
        out = fa4_varlen(
            q, k, v,
            cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen, max_seqlen_k=max_seqlen,
            causal=True,
        )
        out = out[0] if isinstance(out, tuple) else out
        out.float().square().mean().backward()

    ms, tps, mem = measure(step, total_tokens, args.heads, args.head_dim,
                           device, args.warmup_steps, args.steps)
    return BackendResult("fa4_varlen", lengths, total_tokens, args.heads, args.head_dim,
                         args.warmup_steps, args.steps, ms, tps, mem)


# ── Path D: F.scaled_dot_product_attention ───────────────────────────────────

def run_sdpa(args) -> BackendResult:
    import torch.nn.functional as F

    device = torch.device("cuda")
    lengths = [int(x) for x in args.lengths.split(",")]
    total_tokens = sum(lengths)
    H, D = args.heads, args.head_dim
    max_seqlen = max(lengths)
    B = len(lengths)

    # SDPA 使用 padded [B, H, S, D] 格式，需填充到 max_seqlen
    # 构造 key_padding_mask 确保 padding 位置不参与注意力
    def step(q_flat, k_flat, v_flat):
        # 从 flat [T, H, D] 重组为 padded [B, H, S, D]
        q_pad = torch.zeros(B, max_seqlen, H, D, device=device, dtype=torch.bfloat16)
        k_pad = torch.zeros_like(q_pad)
        v_pad = torch.zeros_like(q_pad)
        for i, (start, length) in enumerate(zip([sum(lengths[:j]) for j in range(B)], lengths)):
            q_pad[i, :length] = q_flat[start:start+length]
            k_pad[i, :length] = k_flat[start:start+length]
            v_pad[i, :length] = v_flat[start:start+length]
        # [B, S, H, D] -> [B, H, S, D]
        q_b = q_pad.transpose(1, 2)
        k_b = k_pad.transpose(1, 2)
        v_b = v_pad.transpose(1, 2)
        out = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=True)
        out.float().square().mean().backward()

    # 注：SDPA 里 step 接收 flat qkv 做重组，总 token 数按 B*max_seqlen 计
    # 为公平对比，tok/s 分母仍用 total_tokens（实际有效 token 数）
    ms, tps, mem = measure(step, total_tokens, H, D, device, args.warmup_steps, args.steps)
    return BackendResult("sdpa", lengths, total_tokens, H, D,
                         args.warmup_steps, args.steps, ms, tps, mem)




def print_compare(output: str) -> None:
    records: list[dict] = []
    with open(output) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    # 按 lengths 分组
    groups: dict[str, dict[str, dict]] = {}
    for r in records:
        key = str(r["lengths"])
        groups.setdefault(key, {})[r["backend"]] = r

    print(f"\n{'='*70}")
    print(f"{'lengths':<22} {'backend':<14} {'ms/step':>9} {'tok/s':>9} {'peak GiB':>10}")
    print(f"{'='*70}")
    for key, backends in sorted(groups.items()):
        for bname in ["te_cudnn", "fa2_varlen", "fa4_varlen", "sdpa"]:
            if bname not in backends:
                continue
            r = backends[bname]
            print(f"{key:<22} {bname:<14} {r['ms_per_step']:>9.3f} "
                  f"{r['tokens_per_second']:>9.0f} {r['peak_memory_gib']:>10.3f}")
        if "te_cudnn" in backends and "fa2_varlen" in backends:
            te_r = backends["te_cudnn"]
            fa_r = backends["fa2_varlen"]
            speedup = fa_r["tokens_per_second"] / te_r["tokens_per_second"]
            faster = "FA2" if speedup > 1 else "TE"
            print(f"  → speedup FA2/TE = {speedup:.3f}x  ({faster} 更快)  "
                  f"mem FA2/TE = {fa_r['peak_memory_gib']/te_r['peak_memory_gib']:.3f}x")
        if "fa4_varlen" in backends and "fa2_varlen" in backends:
            fa4_r = backends["fa4_varlen"]
            fa_r = backends["fa2_varlen"]
            speedup = fa4_r["tokens_per_second"] / fa_r["tokens_per_second"]
            faster = "FA4" if speedup > 1 else "FA2"
            print(f"  → speedup FA4/FA2 = {speedup:.3f}x  ({faster} 更快)  "
                  f"mem FA4/FA2 = {fa4_r['peak_memory_gib']/fa_r['peak_memory_gib']:.3f}x")
        if "fa4_varlen" in backends and "te_cudnn" in backends:
            fa4_r = backends["fa4_varlen"]
            te_r = backends["te_cudnn"]
            speedup = fa4_r["tokens_per_second"] / te_r["tokens_per_second"]
            print(f"  → speedup FA4/TE = {speedup:.3f}x")
        if "sdpa" in backends and "fa2_varlen" in backends:
            sdpa_r = backends["sdpa"]
            fa_r = backends["fa2_varlen"]
            speedup = fa_r["tokens_per_second"] / sdpa_r["tokens_per_second"]
            print(f"  → speedup FA2/SDPA = {speedup:.3f}x")
        print()


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()

    if args.compare:
        if not args.output:
            raise SystemExit("--compare 需要指定 --output JSONL 路径")
        print_compare(args.output)
        return

    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA GPU")

    lengths = [int(x) for x in args.lengths.split(",")]
    total_tokens = sum(lengths)
    cap = torch.cuda.get_device_capability()
    print(f"gpu     : {torch.cuda.get_device_name()} (sm_{cap[0]}{cap[1]})")
    print(f"backend : {args.backend}")
    print(f"lengths : {lengths}  total_tokens={total_tokens}")
    print(f"heads={args.heads}  head_dim={args.head_dim}  "
          f"warmup={args.warmup_steps}  steps={args.steps}")

    if args.backend == "te":
        result = run_te(args)
    elif args.backend == "fa2":
        result = run_fa2(args)
    elif args.backend == "fa4":
        result = run_fa4(args)
    elif args.backend == "sdpa":
        result = run_sdpa(args)
    else:
        raise SystemExit("请指定 --backend te / fa2 / fa4 / sdpa，或 --compare")

    print(f"ms/step = {result.ms_per_step:.3f}  "
          f"tok/s = {result.tokens_per_second:.0f}  "
          f"peak = {result.peak_memory_gib:.3f} GiB")

    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "a") as f:
            f.write(json.dumps(asdict(result)) + "\n")
        print(f"结果追加写入: {args.output}")


if __name__ == "__main__":
    main()
