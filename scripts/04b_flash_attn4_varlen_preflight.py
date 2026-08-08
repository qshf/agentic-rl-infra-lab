#!/usr/bin/env python3
"""FA4 varlen 重检探针（第 4 课续篇，对应 04-flash-attn-blackwell-recheck-plan §3.2）。

这个脚本对 flash-attn-4 (FA4) 只回答一个时间戳问题：当前这版 FA4 beta 在 RTX 5090
(Blackwell sm_120) 上，能否真正执行 varlen/packed 的 forward+backward —— 03 §8.2 的
``4.0.0b15`` 在 CuTe 编译阶段就报 layout 错，forward 都没到，本脚本看新 beta 修没修。

与 ``04_megatron_te_thd_spike.py`` 互不调用：那条是已 PASSED 的 TE/cuDNN 基线，本脚本
只是 FA4 后端可用性的独立探针，不与 reference 做数值 parity（对齐原 FA2 探针的定位——
只证 kernel 能否在本 GPU 执行，import 成功不算数）。

**实测确定的 API（2026-08-08，te-cudnn 镜像自带的 flash_attn_4 4.0.0b15）**：FA4 的
varlen 入口是 ``flash_attn.cute.flash_attn_varlen_func``，接**分离**的 q/k/v（不是 FA2 的
qkvpacked），签名 ``(q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
causal=...)``。本脚本默认直接用这个入口；若将来 beta 改了 API 导致 import/签名不符，退回
自动发现兜底（见 ``discover_varlen_entry``），并打印实测 signature 供人工核对。
"""

from __future__ import annotations

import inspect


# 实测确定的 FA4 varlen 入口（模块路径, 函数名）。将来 beta 若改路径，加候选即可。
KNOWN_VARLEN_ENTRIES = [
    ("flash_attn.cute", "flash_attn_varlen_func"),
]


def load_known_varlen():
    """优先按实测路径取 FA4 varlen 入口，返回 (func, "mod.func", version) 或 None。"""
    import importlib

    for mod_name, func_name in KNOWN_VARLEN_ENTRIES:
        try:
            module = importlib.import_module(mod_name)
        except ImportError:
            continue
        func = getattr(module, func_name, None)
        if callable(func):
            version = getattr(module, "__version__", "<无 __version__>")
            return func, f"{mod_name}.{func_name}", version
    return None


def discover_varlen_entry():
    """兜底：在候选顶层模块里自动发现任何含 varlen 的可调用（应对 beta API 漂移）。

    返回 (func, "mod.func", version, all_callables) 或 (None, None, None, [...])。
    """
    import importlib

    candidates = ["flash_attn.cute", "flash_attn_4", "flash_attn"]
    surface: list[str] = []
    for mod_name in candidates:
        try:
            module = importlib.import_module(mod_name)
        except ImportError:
            continue
        names = [n for n in dir(module) if callable(getattr(module, n, None))]
        surface = [f"{mod_name}.{n}" for n in names]
        varlen = [n for n in names if "varlen" in n.lower()]
        if varlen:
            name = varlen[0]
            version = getattr(module, "__version__", "<无 __version__>")
            return getattr(module, name), f"{mod_name}.{name}", version, surface
    return None, None, None, surface


def run_varlen_smoke(func, func_name: str) -> None:
    """按 [5,3] 冒烟 → [128,96] 真尺寸各跑一次 varlen forward+backward。

    用实测的 FA4 分离 q/k/v 签名调用。若签名不符而 TypeError，打印其 signature 供核对。
    """
    import torch

    for lengths in ([5, 3], [128, 96]):
        heads, head_dim = 4, 64
        total = sum(lengths)
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device="cuda")

        def make():
            return torch.randn(
                total, heads, head_dim,
                dtype=torch.bfloat16, device="cuda", requires_grad=True,
            )

        q, k, v = make(), make(), make()
        try:
            output = func(
                q, k, v,
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max(lengths),
                max_seqlen_k=max(lengths),
                causal=True,
            )
        except TypeError as exc:
            try:
                sig = str(inspect.signature(func))
            except (TypeError, ValueError):
                sig = "<无法内省签名，可能是 C 扩展>"
            raise RuntimeError(
                f"FA4 varlen 入口 {func_name} 签名与实测不同：{exc}\n"
                f"  实际 signature: {sig}\n"
                f"  请按实际 API 调整调用后复跑。"
            ) from exc
        # FA4 return_lse 时返回 (out, lse)；默认只返回 out。取第一个张量做反向。
        out_tensor = output[0] if isinstance(output, tuple) else output
        out_tensor.float().square().mean().backward()
        torch.cuda.synchronize()
        grad = q.grad
        finite = bool(torch.isfinite(grad).all().item())
        print(
            f"  lengths={lengths} cu_seqlens={offsets} "
            f"grad_norm={grad.float().norm().item():.6f} grad_finite={finite}",
            flush=True,
        )
        if not finite:
            raise AssertionError(f"FA4 varlen backward 在 lengths={lengths} 产生非有限梯度")


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("FA4 preflight requires a CUDA GPU")
    capability = torch.cuda.get_device_capability()
    print(f"gpu={torch.cuda.get_device_name()} capability=sm_{capability[0]}{capability[1]}")

    known = load_known_varlen()
    if known is not None:
        func, func_name, version = known
    else:
        # 实测入口不在了（beta 改 API），退回自动发现。
        func, func_name, version, surface = discover_varlen_entry()
        if func is None:
            # 无 varlen 入口本身就是有效结论（对齐 03 §5.3），打印 API 面供记录后退出。
            print("FA4 无 varlen packed API（实测入口与自动发现均未命中）")
            print(f"  候选模块顶层可调用符号（供人工核对）：{sorted(surface)}")
            return

    print(f"flash_attn version={version}")
    print(f"FA4 varlen 入口：{func_name}，开始 forward+backward 冒烟")
    run_varlen_smoke(func, func_name)
    print(f"PASSED: FA4 varlen forward/backward via {func_name}", flush=True)


if __name__ == "__main__":
    main()
