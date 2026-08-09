"""Minimal reproducer: TE cuDNN FusedAttention THD backward produces wrong gradients on sm_120.
No Megatron dependency. Compares TE backward grad against a plain per-sequence SDPA reference.
"""
import os
import torch
import transformer_engine
import transformer_engine.pytorch as te

def versions():
    import subprocess
    print("== versions ==")
    print("torch      :", torch.__version__)
    print("TE         :", transformer_engine.__version__)
    print("GPU        :", torch.cuda.get_device_name(), torch.cuda.get_device_capability())
    try:
        print("cuDNN(torch):", torch.backends.cudnn.version())
    except Exception as e:
        print("cuDNN(torch): ?", e)
    for mod in ("transformer_engine",):
        pass
    print()

device = "cuda"
H, D = 8, 128

def mk(total):
    torch.manual_seed(42)
    return [torch.randn(total, H, D, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]

def ref(q, k, v, lengths):
    outs = []; s = 0
    for l in lengths:
        qi = q[s:s+l].transpose(0, 1); ki = k[s:s+l].transpose(0, 1); vi = v[s:s+l].transpose(0, 1)
        o = torch.nn.functional.scaled_dot_product_attention(qi.float(), ki.float(), vi.float(), is_causal=True)
        outs.append(o.transpose(0, 1)); s += l
    return torch.cat(outs, 0)

def run(lengths):
    total = sum(lengths); offs = [0]
    for l in lengths: offs.append(offs[-1] + l)
    cu = torch.tensor(offs, device=device, dtype=torch.int32)
    qr, kr, vr = mk(total); ref(qr, kr, vr, lengths).float().sum().backward(); gref = qr.grad.float()
    q, k, v = mk(total)
    attn = te.DotProductAttention(num_attention_heads=H, kv_channels=D, attention_dropout=0.0,
        qkv_format="thd", attn_mask_type="padding_causal").to(device).train()
    o = attn(q, k, v, qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu,
             max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths)).view(total, H, D)
    out_cos = torch.nn.functional.cosine_similarity(
        o.detach().flatten()[None].float(),
        ref(qr.detach().requires_grad_(), kr.detach().requires_grad_(), vr.detach().requires_grad_(), lengths).flatten()[None].float()).item()
    o.float().sum().backward(); g = q.grad.float()
    gcos = torch.nn.functional.cosine_similarity(g.flatten()[None], gref.flatten()[None]).item()
    tag = "OK " if gcos > 0.99 else "BAD"
    print(f"  {tag} lengths={str(lengths):10s} out_cos={out_cos:.6f}  q_grad_cos={gcos:.4f}  "
          f"q_grad_norm={g.norm():.3e} (ref {gref.norm():.2f})")

versions()
be = f"NVTE_FUSED_ATTN={os.environ.get('NVTE_FUSED_ATTN','<unset>')} NVTE_FLASH_ATTN={os.environ.get('NVTE_FLASH_ATTN','<unset>')}"
print(f"== backend env: {be} ==")
for L in [[128], [128, 96], [128, 128], [256, 256]]:
    run(L)
