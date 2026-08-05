"""第 4 课的可选 FA2 后端预检，不是当前 TE/cuDNN 主实验。

这个脚本直接调用 ``flash_attn_varlen_qkvpacked_func``，只回答一个环境兼容性问题：
当前 GPU、CUDA 和 flash-attn 安装能否真正执行 FA2 varlen 的 forward/backward。仅仅
``import flash_attn`` 成功不能证明 wheel 中包含当前 GPU 架构可用的 CUDA kernel。

它与 ``04_megatron_te_thd_spike.py`` 互不调用，也不能替代后者的正确性比较。后者通过
Transformer Engine 接收 Megatron ``PackedSeqParams``，并将输出及 Q/K/V 梯度与逐序列
PyTorch reference 比较；当前 RTX 5090 验证路线设置 ``NVTE_FLASH_ATTN=0``，实际使用
cuDNN，因此不依赖本脚本通过。

保留本脚本是为了检查仍直接依赖 FA2 varlen API 的环境或框架路径，以及将来切换 attention
backend 时快速判断 FA2 是否可用。
"""

from __future__ import annotations


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("FlashAttention preflight requires a CUDA GPU")
    capability = torch.cuda.get_device_capability()
    print(f"gpu={torch.cuda.get_device_name()} capability=sm_{capability[0]}{capability[1]}")
    try:
        from flash_attn import flash_attn_varlen_qkvpacked_func
    except ImportError as exc:
        raise RuntimeError(
            "flash-attn v2 varlen API is absent; the optional direct-FA2 path cannot run."
        ) from exc

    # 两条序列长度分别为 5 和 3，打平后共有 8 个 token。cu_seqlens=[0,5,8]
    # 告诉 varlen kernel：第 0 条序列占 [0,5)，第 1 条占 [5,8)。这个预检确认
    # kernel 能消费边界并完成反向传播，但不与 reference 比较，不能单独证明数值正确。
    cu_seqlens = torch.tensor([0, 5, 8], dtype=torch.int32, device="cuda")
    qkv = torch.randn(8, 3, 4, 64, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    try:
        output = flash_attn_varlen_qkvpacked_func(
            qkv,
            cu_seqlens,
            max_seqlen=5,
            dropout_p=0.0,
            causal=True,
        )
        output.float().square().mean().backward()
        torch.cuda.synchronize()
    except Exception as exc:
        raise RuntimeError(
            "FlashAttention-2 imported but its varlen forward/backward kernel did not execute on this GPU."
        ) from exc
    print(f"PASSED: FA2 varlen forward/backward, grad_norm={qkv.grad.float().norm().item():.6f}")


if __name__ == "__main__":
    main()
