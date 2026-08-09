"""TE cuDNN THD backward 梯度 bug 诊断（二）：按 mask 类型 + 分序列 token 段看 grad norm。

结论见 docs/04-flash-attn-blackwell-recheck-plan.md §3b.4。冒烟枪：packed batch 中
第一条序列 [0:128] 梯度正常（norm~286），第二条 [128:224] 爆炸（norm~2e10）——
cuDNN THD backward 处理 cu_seqlens 非零偏移的索引/累加 bug，forward 不受影响。
在 te-cudnn-system-spike 镜像内跑：
  docker run --rm --gpus all -v $REPO:/w -w /w agentic-rl-infra-lab:te-cudnn-system-spike \
    python docs/investigations/te-sm120-cudnn-bwd/repro/02_by_seq_norm.py
"""
import os
os.environ.setdefault("NVTE_FLASH_ATTN", "0")
os.environ.setdefault("NVTE_FUSED_ATTN", "1")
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
        o=torch.nn.functional.scaled_dot_product_attention(qi.float(),ki.float(),vi.float(),is_causal=True)
        outs.append(o.transpose(0,1)); s+=l
    return torch.cat(outs,0)

def te_run(mask):
    q,k,v=mk()
    attn=te.DotProductAttention(num_attention_heads=H,kv_channels=D,attention_dropout=0.0,
        qkv_format="thd",attn_mask_type=mask).to(device).train()
    o=attn(q,k,v,qkv_format="thd",cu_seqlens_q=cu,cu_seqlens_kv=cu,
        max_seqlen_q=max(lengths),max_seqlen_kv=max(lengths)).view(total,H,D)
    o.float().sum().backward()
    return o.detach(), q.grad.float()

# reference grad (sum loss)
qr,kr,vr=mk(); oref=ref(qr,kr,vr); oref.float().sum().backward(); gref=qr.grad.float()
print(f"ref      : out_norm={oref.norm():.3f} qgrad_norm={gref.norm():.3f}")
for mask in ["padding_causal","causal"]:
    try:
        o,g=te_run(mask)
        # 按 token 位置看 grad norm：seq0 [0:128], seq1 [128:224]
        g_seq0=g[:128].norm(); g_seq1=g[128:].norm()
        outcos=torch.nn.functional.cosine_similarity(o.flatten()[None].float(),oref.flatten()[None].float()).item()
        gcos=torch.nn.functional.cosine_similarity(g.flatten()[None],gref.flatten()[None]).item()
        print(f"TE {mask:15s}: out_norm={o.norm():.3f} out_cos={outcos:.6f} | qgrad_norm={g.norm():.3e} gcos={gcos:.4f} | seq0={g_seq0:.3e} seq1={g_seq1:.3e}")
    except Exception as e:
        print(f"TE {mask:15s}: ERROR {type(e).__name__}: {str(e)[:80]}")
