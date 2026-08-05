#!/usr/bin/env python3
"""第 4 课主实验：验证 Megatron/Transformer Engine 的 THD packed attention。

这个脚本通过 Megatron ``PackedSeqParams`` 把 ``cu_seqlens`` 等边界传给 Transformer
Engine ``DotProductAttention``，再与“逐条序列分别计算”的 PyTorch reference 比较
forward 输出和 Q/K/V backward 梯度。它验证的是 packed sequence 之间不会发生 attention
或梯度泄漏，而不只是某个 CUDA kernel 能否启动。

它不会导入或调用 ``04_flash_attn_preflight.py``。Transformer Engine 会根据环境选择实际
attention backend；本项目当前在 RTX 5090 上验证通过的路线设置
``NVTE_FLASH_ATTN=0``，使用 cuDNN fused attention。因此旁边的 FA2 预检是可选的后端
兼容性探针，不是运行本实验的前置条件。

本实验仍是 attention 层级的 correctness spike：它没有经过完整 Megatron 模型层，也不训练
Qwen，更不提供端到端 learner 吞吐结论。
"""

from __future__ import annotations

import json
import os
from argparse import ArgumentParser
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as functional
import transformer_engine.pytorch as transformer_engine
from megatron.core.packed_seq_params import PackedSeqParams


@dataclass
class SpikeResult:
    gpu_name: str
    compute_capability: tuple[int, int]
    torch: str
    qkv_format: str
    sequence_lengths: list[int]
    cu_seqlens: list[int]
    te_output_shape: list[int]
    output_max_abs_error: float
    q_grad_max_abs_error: float
    k_grad_max_abs_error: float
    v_grad_max_abs_error: float
    te_grad_norm: float
    peak_memory_bytes: int
    nvte_debug: str | None
    nvte_debug_level: str | None


def padded_reference(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, lengths: list[int]
) -> torch.Tensor:
    """Run causal attention separately per sequence, preserving packed boundaries."""
    # query [seq_len, heads, head_dim], key [seq_len, heads, head_dim], value [seq_len, heads, head_dim]
    outputs: list[torch.Tensor] = []
    start = 0
    for length in lengths:
        end = start + length
        q = query[start:end].permute(1, 0, 2).unsqueeze(0) # [1, heads, seq_len, head_dim]
        k = key[start:end].permute(1, 0, 2).unsqueeze(0)
        v = value[start:end].permute(1, 0, 2).unsqueeze(0)
        output = functional.scaled_dot_product_attention(q, k, v, is_causal=True) # [1, heads, seq_len, head_dim]
        outputs.append(output.squeeze(0).permute(1, 0, 2)) # [seq_len, heads, head_dim]
        start = end
    return torch.cat(outputs, dim=0) # [total_tokens, heads, head_dim]


def max_abs_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual.float() - expected.float()).abs().max().item())


def require_finite(name: str, tensor: torch.Tensor) -> None:
    """Reject non-finite results before reducing errors to a scalar."""
    if not torch.isfinite(tensor).all():
        raise AssertionError(f"{name} contains NaN or infinity")


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--lengths", default="128,96", help="Comma-separated packed sequence lengths")
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=64)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This spike requires CUDA.")

    torch.manual_seed(7)
    device = torch.device("cuda")
    lengths = [int(value) for value in args.lengths.split(",")] # [128, 96]
    if not lengths or min(lengths) <= 0:
        raise ValueError("--lengths must contain positive integers")
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length) # [0, 128, 224]
    cu_seqlens = torch.tensor(offsets, device=device, dtype=torch.int32)
    total_tokens, heads, head_dim = sum(lengths), args.heads, args.head_dim

    # Megatron uses these fields in PackedSeqParams. This isolated spike passes
    # them to TE explicitly, without exercising Megatron model-layer plumbing.
    packed = PackedSeqParams(
        qkv_format="thd",
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_kv=cu_seqlens,
        max_seqlen_q=max(lengths),
        max_seqlen_kv=max(lengths),
        total_tokens=total_tokens,
    )

    def make_qkv() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(
            torch.randn(
                total_tokens,
                heads,
                head_dim,
                device=device,
                dtype=torch.bfloat16,
                requires_grad=True,
            )
            for _ in range(3)
        )

    query, key, value = make_qkv()
    ref_query = query.detach().clone().requires_grad_(True)
    ref_key = key.detach().clone().requires_grad_(True)
    ref_value = value.detach().clone().requires_grad_(True)

    attention = transformer_engine.DotProductAttention(
        num_attention_heads=heads,
        kv_channels=head_dim,
        attention_dropout=0.0,
        qkv_format=packed.qkv_format,
        # THD encodes sequence boundaries with cu_seqlens. TE requires a
        # padding-aware mask label even though no material padding is present.
        attn_mask_type="padding_causal",
    ).to(device)
    attention.train()

    torch.cuda.reset_peak_memory_stats(device)
    output = attention(
        query,
        key,
        value,
        qkv_format=packed.qkv_format,
        cu_seqlens_q=packed.cu_seqlens_q,
        cu_seqlens_kv=packed.cu_seqlens_kv,
        max_seqlen_q=packed.max_seqlen_q,
        max_seqlen_kv=packed.max_seqlen_kv,
    ) # [total_tokens, hidden_size]
    loss = output.float().square().mean() # [total_tokens, hidden_size] -> scalar
    loss.backward()

    # TE returns THD output as [total_tokens, hidden_size], while its Q/K/V
    # inputs use [total_tokens, heads, head_dim]. Restore the latter layout
    # only for comparison with the explicit per-sequence reference.
    output_thd = output.reshape_as(query) # [total_tokens, heads, head_dim]

    reference_output = padded_reference(ref_query, ref_key, ref_value, lengths) # [total_tokens, heads, head_dim]
    reference_loss = reference_output.float().square().mean() # [total_tokens, heads, head_dim] -> scalar
    reference_loss.backward()

    for name, tensor in {
        "TE output": output_thd,
        "reference output": reference_output,
        "TE query gradient": query.grad,
        "TE key gradient": key.grad,
        "TE value gradient": value.grad,
        "reference query gradient": ref_query.grad,
        "reference key gradient": ref_key.grad,
        "reference value gradient": ref_value.grad,
    }.items():
        require_finite(name, tensor)

    result = SpikeResult(
        gpu_name=torch.cuda.get_device_name(device),
        compute_capability=torch.cuda.get_device_capability(device),
        torch=torch.__version__,
        qkv_format=packed.qkv_format,
        sequence_lengths=lengths,
        cu_seqlens=cu_seqlens.cpu().tolist(),
        te_output_shape=list(output.shape),
        output_max_abs_error=max_abs_error(output_thd, reference_output),
        q_grad_max_abs_error=max_abs_error(query.grad, ref_query.grad),
        k_grad_max_abs_error=max_abs_error(key.grad, ref_key.grad),
        v_grad_max_abs_error=max_abs_error(value.grad, ref_value.grad),
        te_grad_norm=float(torch.linalg.vector_norm(query.grad.float()).item()),
        peak_memory_bytes=int(torch.cuda.max_memory_allocated(device)),
        nvte_debug=os.getenv("NVTE_DEBUG"),
        nvte_debug_level=os.getenv("NVTE_DEBUG_LEVEL"),
    )
    print(json.dumps(asdict(result), indent=2), flush=True)

    tolerance = 0.08
    errors = [
        result.output_max_abs_error,
        result.q_grad_max_abs_error,
        result.k_grad_max_abs_error,
        result.v_grad_max_abs_error,
    ]
    if max(lengths) > 1 and result.te_grad_norm == 0.0:
        raise AssertionError("TE backward produced zero Q gradients")
    if max(errors) > tolerance:
        raise AssertionError(f"packed/reference parity error {max(errors):.6f} > {tolerance}")
    print("PASSED: TE THD forward/backward and per-sequence parity", flush=True)


if __name__ == "__main__":
    main()
