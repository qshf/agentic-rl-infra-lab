"""TE cuDNN THD backward 梯度 bug 诊断（一）：两种 loss × TE vs 手写 per-seq reference。

结论见 docs/04-flash-attn-blackwell-recheck-plan.md §3b.4。
在 te-cudnn-system-spike 镜像内跑（NVTE_FLASH_ATTN=0 强制 cuDNN FusedAttention）：
  docker run --rm --gpus all -v $REPO:/w -w /w agentic-rl-infra-lab:te-cudnn-system-spike \
    python docs/investigations/te-sm120-cudnn-bwd/repro/01_two_loss_vs_ref.py
预期：out_cos≈1.0（forward 对），但 TE q_grad 与 reference cosine≈0.03–0.30（backward 崩）。
"""
import os
os.environ.setdefault("NVTE_FLASH_ATTN", "0")
os.environ.setdefault("NVTE_FUSED_ATTN", "1")
import torch
import transformer_engine.pytorch as te

torch.manual_seed(0)
device = "cuda"
lengths = [128, 96]
H, D = 8, 128
total = sum(lengths)
offs = [0]
for l in lengths: offs.append(offs[-1]+l)
cu = torch.tensor(offs, device=device, dtype=torch.int32)

def mk():
    torch.manual_seed(42)
    return [torch.randn(total, H, D, device=device, dtype=torch.bfloat16, requires_grad=True) for _ in range(3)]

# per-sequence reference (纯 pytorch，逐条 causal，无 padding 跨界)
def ref(q,k,v):
    outs=[]
    s=0
    for l in lengths:
        qi,ki,vi = q[s:s+l], k[s:s+l], v[s:s+l]  # [l,H,D]
        qi_=qi.transpose(0,1); ki_=ki.transpose(0,1); vi_=vi.transpose(0,1)  # [H,l,D]
        o = torch.nn.functional.scaled_dot_product_attention(qi_.float(),ki_.float(),vi_.float(),is_causal=True)
        outs.append(o.transpose(0,1))  # [l,H,D]
        s+=l
    return torch.cat(outs,0)  # [total,H,D]

def te_fwd(q,k,v):
    attn = te.DotProductAttention(num_attention_heads=H, kv_channels=D,
        attention_dropout=0.0, qkv_format="thd", attn_mask_type="padding_causal").to(device).train()
    return attn(q,k,v, qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu,
        max_seqlen_q=max(lengths), max_seqlen_kv=max(lengths)).view(total,H,D)

for loss_name, lossfn in [("sum", lambda o: o.float().sum()),
                          ("sqmean", lambda o: o.float().square().mean())]:
    # TE
    q,k,v = mk()
    o_te = te_fwd(q,k,v)
    lossfn(o_te).backward()
    qg_te = q.grad.float().clone()
    # reference (same loss)
    qr,kr,vr = mk()
    o_ref = ref(qr,kr,vr)
    lossfn(o_ref).backward()
    qg_ref = qr.grad.float().clone()
    cos = torch.nn.functional.cosine_similarity(qg_te.flatten()[None], qg_ref.flatten()[None]).item()
    print(f"[{loss_name:7s}] out_cos={torch.nn.functional.cosine_similarity(o_te.flatten()[None].float(),o_ref.flatten()[None].float()).item():.6f}  "
          f"q_grad: te_norm={qg_te.norm():.3f} ref_norm={qg_ref.norm():.3f} cos={cos:.6f}")
