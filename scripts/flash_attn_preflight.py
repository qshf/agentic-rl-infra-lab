"""Exercise the exact FlashAttention-2 varlen kernel required by V7 packing."""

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
            "flash-attn v2 varlen API is absent. This container cannot run the V7 packing path."
        ) from exc

    # Two independent sequences, lengths 5 and 3.  cu_seqlens is the boundary
    # metadata that must prevent the second trajectory from attending to the first.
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
