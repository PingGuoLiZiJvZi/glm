"""A single new prompt has no pruned positions through 2048 tokens."""
import torch
import torch.nn.functional as F

from .check_mhc import _whole64
from .snapshot import compare,finite


SIZES=(128,256,512,1024,2048)
LONG=(4096,8192)
MIXED_PROMPTS=tuple(n-32 for n in SIZES)


def eligible(batch):
    return len(batch.requests)==1 and not batch.requests[0].history and batch.n in SIZES


def mixed_eligible(batch,sizes=SIZES):
    req=batch.requests
    return (len(req)==33 and batch.n in sizes and not req[-1].decode
            and req[-1].history==0 and req[-1].length==batch.n-32
            and all(r.decode and r.length==1 and r.history>=2047 for r in req[:-1])
            and batch.row_map==tuple(range(batch.n)))


def mixed_native(q,kv,selected,exp):
    # check_dsa.dsa supplies one request at a time. Every prompt in this
    # branch has at least 96 rows and a fresh KV history.
    from . import decoded
    return (decoded.native if len(q)==1 else native)(q,kv,selected,exp)


def masked_eligible(batch):
    return ((len(batch.requests)==1 and not batch.requests[0].history and batch.n in LONG)
            or mixed_eligible(batch,LONG))


def masked_native(q,kv,selected,exp):
    from . import decoded, masked
    return (decoded.native if len(q)==1 else masked.native)(q,kv,selected,exp)


def emit(p,layer,q,kv,page_ptr,stride,logits,vt,dst,*,selected=0,limit=2048):
    if limit>2048 and not selected:
        raise ValueError("pruned attention requires selected positions")
    for start in range(0,limit if limit>2048 else 1,512):
        group=str(layer) if not start else f"{layer}.chunk{start}"
        lo=len(p.ops)
        p.add(f"{group}.qk",31,q,kv,page_ptr,stride,logits)
        if not start:
            p.ops[-1][29]=1
            p.add(f"{group}.transpose",32,kv,page_ptr,stride,vt)
        p.add(f"{group}.causal",33,logits,selected)
        p.add(f"{group}.pv",30,logits,vt,dst,0,1,1)
        for op in p.ops[lo:]:
            op[27]=start


def native(q,kv,selected,exp,*,details=False):
    from .ordered import router_linear,div
    n=len(q)
    if (q.shape!=(n,16,512) or kv.shape!=(n,512)
            or n not in SIZES+MIXED_PROMPTS):
        raise ValueError("invalid full causal inputs")
    # This check is also made against the live device in verify_front.
    pos=torch.arange(selected.size(1),dtype=torch.int32)
    visible=pos[None,:]<=torch.arange(n)[:,None]
    compare("causal","indexer","chronological positions",
            torch.where(visible,pos,-1),selected)
    if hasattr(torch.npu,"matmul"):
        torch.npu.matmul.allow_hf32=False
    raw=router_linear(q.reshape(-1,512),kv)
    masked=raw.view(n,16,n).masked_fill(~visible[:,None,:n],-torch.inf).view(-1,n)
    x=masked*(1./16.)
    e=exp(x-x.amax(1,keepdim=True))
    lanes=F.pad(e,(0,-n%64)) if n%64 else e
    blocks=_whole64(lanes.unflatten(1,(-1,64)))
    total=_whole64(F.pad(blocks,(0,64-blocks.size(1))))
    prob=div(e,total[:,None].expand_as(e))
    vt=kv.T.float().contiguous()
    out=pv_native(prob,vt)
    return dict(raw=raw,vt=vt,prob=prob,out=out) if details else out


def pv_native(prob,vt):
    n=prob.size(1)
    y=torch.empty(n*16,512)
    for group,chunk in enumerate(prob.split(128)):
        k=(group//2+1)*16
        a=chunk[:,:k].contiguous().npu()
        # The native 512-column algorithm can split the K reduction.
        # Match the actual 128 x 128 FP32 panels before the BF16 cast.
        for j,panel in enumerate(vt.split(128)):
            b=panel[:,:k].contiguous().npu()
            y[group*128:(group+1)*128,j*128:(j+1)*128]=torch.mm(a,b.T).cpu()
    finite("causal",y)
    return y.view(n,16,512).bfloat16()
