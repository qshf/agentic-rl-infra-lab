import os
os.environ.setdefault("NVTE_FLASH_ATTN","0"); os.environ.setdefault("NVTE_FUSED_ATTN","1")
import torch, transformer_engine.pytorch as te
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
def trial(lengths, mask):
    total=sum(lengths); offs=[0]
    for l in lengths: offs.append(offs[-1]+l)
    cu=torch.tensor(offs,device=device,dtype=torch.int32)
    qr,kr,vr=mk(total); ref(qr,kr,vr,lengths).float().sum().backward(); gref=qr.grad.float()
    q,k,v=mk(total)
    attn=te.DotProductAttention(num_attention_heads=H,kv_channels=D,attention_dropout=0.0,
        qkv_format="thd",attn_mask_type=mask).to(device).train()
    o=attn(q,k,v,qkv_format="thd",cu_seqlens_q=cu,cu_seqlens_kv=cu,max_seqlen_q=max(lengths),max_seqlen_kv=max(lengths)).view(total,H,D)
    ocos=torch.nn.functional.cosine_similarity(o.detach().flatten()[None].float(),ref(qr.detach().requires_grad_(),kr.detach().requires_grad_(),vr.detach().requires_grad_(),lengths).flatten()[None].float()).item()
    o.float().sum().backward(); g=q.grad.float()
    gcos=torch.nn.functional.cosine_similarity(g.flatten()[None],gref.flatten()[None]).item()
    v="OK " if gcos>0.99 else "BAD"
    print(f"{v} lengths={str(lengths):14s} mask={mask:16s} out_cos={ocos:.5f} gcos={gcos:.4f} gnorm={g.norm():.3e}(ref{gref.norm():.0f})")
# 单条序列（无 packing）：THD 退化，TE 应无争议正确
for L,m in [([128],"causal"),([128],"padding_causal"),([96],"padding_causal"),([224],"padding_causal"),
            ([128,96],"padding_causal")]:
    try: trial(L,m)
    except Exception as e: print(f"ERR {L} {m}: {type(e).__name__}: {str(e)[:60]}")
