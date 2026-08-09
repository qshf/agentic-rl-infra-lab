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
def trial(lengths):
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
    mult="all%128==0" if all(l%128==0 for l in lengths) else "some%128!=0"
    verdict="OK " if gcos>0.99 else "BAD"
    print(f"{verdict} lengths={str(lengths):18s} total={total:5d} ({mult:12s}) gcos={gcos:.4f} gnorm={g.norm():.3e} (ref {gref.norm():.1f})")
for L in [[128,128],[256,256],[128,96],[128,64],[100,128],[256,128],[128,256],[64,64],[130,128]]:
    try: trial(L)
    except Exception as e: print(f"ERR lengths={L}: {type(e).__name__}: {str(e)[:70]}")
