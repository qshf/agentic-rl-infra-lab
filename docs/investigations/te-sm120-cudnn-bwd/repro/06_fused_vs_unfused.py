"""TE cuDNN THD backward bug——决定性对照：cuDNN Fused vs Unfused（同脚本同输入只换后端）。

结论见 docs/04-flash-attn-blackwell-recheck-plan.md §3b.4。
  cuDNN Fused  (NVTE_FUSED_ATTN=1): [128] gcos=0.44, [128,96] gcos=0.03  ❌ backward 坏
  Unfused (NVTE_FUSED_ATTN=0 NVTE_FLASH_ATTN=0): 两者 gcos=1.0000            ✅ 正确
证明 bug 在 cuDNN Fused backward 内核（sm_120），非 reference/调用姿势。
跑法（te-cudnn-system-spike 镜像）：
  NVTE_FUSED_ATTN=0 NVTE_FLASH_ATTN=0 python docs/investigations/te-sm120-cudnn-bwd/repro/06_fused_vs_unfused.py  # Unfused，应全 OK
  NVTE_FUSED_ATTN=1 NVTE_FLASH_ATTN=0 python docs/investigations/te-sm120-cudnn-bwd/repro/06_fused_vs_unfused.py  # cuDNN Fused，应全 BAD
"""
import os
import torch
device="cuda"; H,D=8,128
def mk(total):
    torch.manual_seed(42)
    return [torch.randn(total,H,D,device=device,dtype=torch.bfloat16,requires_grad=True) for _ in range(3)]
def ref(q,k,v,lengths):
    outs=[];s=0
    for l in lengths:
        qi=q[s:s+l].transpose(0,1);ki=k[s:s+l].transpose(0,1);vi=v[s:s+l].transpose(0,1)
        outs.append(torch.nn.functional.scaled_dot_product_attention(qi.float(),ki.float(),vi.float(),is_causal=True).transpose(0,1)); s+=l
    return torch.cat(outs,0)
def trial(lengths):
    import transformer_engine.pytorch as te
    total=sum(lengths); offs=[0]
    for l in lengths: offs.append(offs[-1]+l)
    cu=torch.tensor(offs,device=device,dtype=torch.int32)
    qr,kr,vr=mk(total); ref(qr,kr,vr,lengths).float().sum().backward(); gref=qr.grad.float()
    q,k,v=mk(total)
    attn=te.DotProductAttention(num_attention_heads=H,kv_channels=D,attention_dropout=0.0,
        qkv_format="thd",attn_mask_type="padding_causal").to(device).train()
    o=attn(q,k,v,qkv_format="thd",cu_seqlens_q=cu,cu_seqlens_kv=cu,max_seqlen_q=max(lengths),max_seqlen_kv=max(lengths)).view(total,H,D)
    o.float().sum().backward(); g=q.grad.float()
    gcos=torch.nn.functional.cosine_similarity(g.flatten()[None],gref.flatten()[None]).item()
    v="OK " if gcos>0.99 else "BAD"
    print(f"  {v} lengths={str(lengths):12s} gcos={gcos:.4f} gnorm={g.norm():.3e}(ref{gref.norm():.0f})")
be=os.environ.get("BE","?")
print(f"[backend forced: NVTE_FUSED_ATTN={os.environ.get('NVTE_FUSED_ATTN')} NVTE_FLASH_ATTN={os.environ.get('NVTE_FLASH_ATTN')}]")
import transformer_engine.pytorch as te
import logging; os.environ["NVTE_DEBUG"]="1"; os.environ["NVTE_DEBUG_LEVEL"]="1"
for L in [[128],[128,96]]:
    trial(L)
