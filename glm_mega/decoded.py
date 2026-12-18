"""Full selected set in one padded panel for sparse one-token queries."""
import torch
import torch.nn.functional as F
from .check_mhc import _whole64
from .snapshot import finite

DEPTH=2064


def eligible(batch):
    return (batch.mode=="decode" and
            sum(min(2048,r.end) for r in batch.requests)>=batch.n*(1024 if batch.n>=3 else 2048))


def leading(batch):
    """Full-history decode rows before one or more prompt requests."""
    req = batch.requests
    n = next((i for i, r in enumerate(req) if not r.decode), len(req))
    if (not 32 <= n < len(req) <= 64 or any(r.decode for r in req[n:])
            or any(r.length != 1 or r.history < 2047 for r in req[:n])
            or batch.row_map != tuple(range(batch.n))):
        return 0
    return n


def aligned_prompt(batch):
    """Fresh, irregular mixed prompt using a complete 32-row masked prefix."""
    from .causal import mixed_eligible, LONG
    n = leading(batch)
    if n and len(batch.requests) == n+1 and not mixed_eligible(batch, LONG):
        prompt = batch.requests[-1]
        if not prompt.history and prompt.length >= 4096:
            return prompt.length//32*32
    return 0


def emit(p,label,q,kv,idx,ptr,stride,logits,vt,dst):
    p.add(f"{label}.decoded_qk",34,q,kv,idx,ptr,stride,logits)
    p.ops[-1][29]=1
    p.add(f"{label}.decoded_vt",36,kv,idx,ptr,stride,vt)
    p.add(f"{label}.decoded_softmax",37,logits)
    p.add(f"{label}.decoded_pv",35,logits,vt,dst)


def native(q,kv,selected,exp,*,details=False):
    from .ordered import router_linear,div
    if q.shape!=(1,16,512) or not len(kv) or selected.shape!=(1,2056):
        raise ValueError("one decode request required")
    pos=selected[0]
    pooled=min(2048,len(kv)//4*4)
    live=pooled+len(kv)%4
    groups=pos[:pooled].view(-1,4)
    if (not torch.all(pos[:live].diff()>0) or pos[0]<0 or pos[live-1]>=len(kv)
            or not (pos[live:]==-1).all() or (groups[:,0]%4).any()
            or not (groups.diff()==1).all()
            or not torch.equal(pos[pooled:live],torch.arange(len(kv)//4*4,len(kv)))):
        raise ValueError("invalid selected prefix or tail")
    keys=F.pad(kv[pos[:live].long()],(0,0,0,DEPTH-live))
    if hasattr(torch.npu,"matmul"):
        torch.npu.matmul.allow_hf32=False
    raw=router_linear(q[0],keys)
    scaled=raw[:,:live]*(1./16.)
    e=exp(scaled-scaled.amax(1,keepdim=True))
    e=F.pad(e,(0,2112-live))
    blocks=_whole64(e.unflatten(1,(-1,64)))
    total=_whole64(F.pad(blocks,(0,31)))
    prob=div(e,total[:,None].expand_as(e))[:,:DEPTH].contiguous()
    vt=keys.float().view(-1,8,512).transpose(1,2).contiguous()
    # Reproduce a complete K reduction on native FP32 panels.
    a=prob.repeat(8,1).npu()
    y=torch.cat([torch.mm(a,panel.contiguous().npu().T).cpu()[:16]
                 for panel in keys.float().T.split(128)],1)
    finite("decoded attention",y)
    out=y.bfloat16().unsqueeze(0)
    return dict(raw=raw,vt=vt,prob=prob,out=out) if details else out
