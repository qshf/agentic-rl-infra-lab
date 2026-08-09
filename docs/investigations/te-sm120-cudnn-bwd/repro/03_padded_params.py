import os
os.environ.setdefault("NVTE_FLASH_ATTN","0"); os.environ.setdefault("NVTE_FUSED_ATTN","1")
import torch, transformer_engine.pytorch as te
device="cuda"; lengths=[128,96]; H,D=8,128; total=sum(lengths)
offs=[0]
for l in lengths: offs.append(offs[-1]+l)
cu=torch.tensor(offs,device=device,dtype=torch.int32)

def mk():
    torch.manual_seed(42)
    return [torch.randn(total,H,D,device=device,dtype=torch.bfloat16,requires_grad=True) for _ in range(3)]
def ref(q,k,v):
    outs=[];s=0
    for l in lengths:
        qi=q[s:s+l].transpose(0,1);ki=k[s:s+l].transpose(0,1);vi=v[s:s+l].transpose(0,1)
        outs.append(torch.nn.functional.scaled_dot_product_attention(qi.float(),ki.float(),vi.float(),is_causal=True).transpose(0,1)); s+=l
    return torch.cat(outs,0)
qr,kr,vr=mk(); oref=ref(qr,kr,vr); oref.float().sum().backward(); gref=qr.grad.float()
print(f"ref: qgrad_norm={gref.norm():.3f}")

def te_run(pass_padded):
    q,k,v=mk()
    attn=te.DotProductAttention(num_attention_heads=H,kv_channels=D,attention_dropout=0.0,
        qkv_format="thd",attn_mask_type="padding_causal").to(device).train()
    kw=dict(qkv_format="thd",cu_seqlens_q=cu,cu_seqlens_kv=cu,max_seqlen_q=max(lengths),max_seqlen_kv=max(lengths))
    if pass_padded:
        kw["cu_seqlens_q_padded"]=cu; kw["cu_seqlens_kv_padded"]=cu
    o=attn(q,k,v,**kw).view(total,H,D); o.float().sum().backward()
    g=q.grad.float()
    gcos=torch.nn.functional.cosine_similarity(g.flatten()[None],gref.flatten()[None]).item()
    print(f"padded={pass_padded}: qgrad_norm={g.norm():.3e} gcos={gcos:.4f} seq0={g[:128].norm():.3e} seq1={g[128:].norm():.3e}")

for pp in [False, True]:
    try: te_run(pp)
    except Exception as e: print(f"padded={pp}: ERROR {type(e).__name__}: {str(e)[:100]}")
