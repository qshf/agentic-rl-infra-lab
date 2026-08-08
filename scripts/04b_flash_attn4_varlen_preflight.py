#!/usr/bin/env python3
"""FA4 varlen 重检探针（第 4 课续篇，对应 04-flash-attn-blackwell-recheck-plan §3.2）。

这个脚本镜像 ``04_flash_attn_preflight.py`` 的结构，但目标是 flash-attn-4 (FA4)
而非 FA2。它只回答一个时间戳问题：当前这版 FA4 beta 在 RTX 5090 (Blackwell sm_120)
上，能否真正执行 varlen/packed 的 forward+backward —— 03 §8.2 的 ``4.0.0b15`` 在
CuTe 编译阶段就报 layout 错，forward 都没到，本次重检看新 beta 修没修。

与 ``04_megatron_te_thd_spike.py`` 互不调用：那条是已 PASSED 的 TE/cuDNN 基线，
本脚本只是 FA4 后端可用性的独立探针，不与 reference 做数值 parity（对齐原 FA2 探针的
定位——只证 kernel 能否在本 GPU 执行，import 成功不算数）。

FA4 不是 FA2 varlen 的 drop-in（03 §5.3），公开示例是 dense Q/K/V，varlen packed
入口的确切名字要以装上后实测为准。因此本脚本不硬编码 API 名，而是：
  1. 打印 ``flash_attn.__version__`` + GPU capability（坐实哪个 beta 在 sm_120 上）；
  2. 自动在模块里发现 varlen/packed 入口；
  3. 若该版本根本没导出 varlen 入口，打印完整 API 面并明确 exit —— 这本身就是有效
     结论（"FA4 <ver> 无 varlen packed API"），对齐 03 §5.3，不假装成功。
"""

from __future__ import annotations

import inspect


def find_flash_attn_module():
    """FA4 的 import 名未定，逐个候选试，返回 (module, import_name)。"""
    candidates = ["flash_attn", "flash_attn_4", "flash_attn4", "flashattn_hopper"]
    errors: list[str] = []
    for name in candidates:
        try:
            module = __import__(name)
            return module, name
        except ImportError as exc:  # noqa: PERF203 - 逐个记录便于报告
            errors.append(f"  import {name}: {exc}")
    joined = "\n".join(errors)
    raise RuntimeError(f"没有找到 FA4 模块，尝试过：\n{joined}")


def discover_varlen_entry(module):
    """在模块顶层发现 varlen/packed 前向入口；找不到返回 None。

    优先 varlen+qkvpacked（与 FA2 探针同形），再退到任何含 varlen 的可调用。
    """
    names = [n for n in dir(module) if callable(getattr(module, n, None))]
    varlen_names = [n for n in names if "varlen" in n.lower()]
    preferred = [n for n in varlen_names if "qkvpacked" in n.lower()]
    ordered = preferred + [n for n in varlen_names if n not in preferred]
    for name in ordered:
        return getattr(module, name), name, names
    return None, None, names


def run_varlen_smoke(func, func_name: str) -> None:
    """按 [5,3] 冒烟 → [128,96] 真尺寸各跑一次 varlen forward+backward。

    FA4 varlen 的精确签名以实测为准；这里用 FA2 varlen_qkvpacked 同形调用
    （qkv=[total,3,heads,head_dim], cu_seqlens, max_seqlen, causal）。若签名不同
    而 TypeError，捕获并打印其 signature，交由用户按实际 API 复跑。
    """
    import torch

    for lengths in ([5, 3], [128, 96]):
        heads, head_dim = 4, 64
        total = sum(lengths)
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device="cuda")
        qkv = torch.randn(
            total, 3, heads, head_dim,
            dtype=torch.bfloat16, device="cuda", requires_grad=True,
        )
        try:
            output = func(
                qkv,
                cu_seqlens,
                max_seqlen=max(lengths),
                dropout_p=0.0,
                causal=True,
            )
        except TypeError as exc:
            try:
                sig = str(inspect.signature(func))
            except (TypeError, ValueError):
                sig = "<无法内省签名，可能是 C 扩展>"
            raise RuntimeError(
                f"FA4 varlen 入口 {func_name} 签名与 FA2 varlen_qkvpacked 不同：{exc}\n"
                f"  实际 signature: {sig}\n"
                f"  请按实际 API 调整调用后复跑（本脚本刻意不猜多种签名）。"
            ) from exc
        # FA4 可能返回 (out, lse) 之类的 tuple；取第一个张量做反向。
        out_tensor = output[0] if isinstance(output, tuple) else output
        out_tensor.float().square().mean().backward()
        torch.cuda.synchronize()
        grad = qkv.grad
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

    module, import_name = find_flash_attn_module()
    version = getattr(module, "__version__", "<无 __version__>")
    print(f"flash_attn module={import_name} version={version}")

    func, func_name, all_callables = discover_varlen_entry(module)
    if func is None:
        # 无 varlen 入口本身就是有效结论（对齐 03 §5.3），打印 API 面供记录后退出。
        print(f"FA4 {version} 无 varlen packed API")
        print(f"  模块顶层可调用符号（供人工核对）：{sorted(all_callables)}")
        return

    print(f"FA4 varlen 入口：{func_name}，开始 forward+backward 冒烟")
    run_varlen_smoke(func, func_name)
    print(f"PASSED: FA4 varlen forward/backward via {func_name}", flush=True)


if __name__ == "__main__":
    main()
