"""Independent native matmuls for a selected causal continuation."""
import torch
import torch.nn.functional as F
from .check_mhc import _whole64
from .snapshot import finite

def eligible(b):
    """Mirror the single continuing prompt selected by the receiver."""
    from .decoded import leading
    n=leading(b)
    return (len(b.requests)==n+1 and not b.requests[n].decode
            and b.requests[n].history>=2047 and b.requests[n].length>=40)


def continuation(q,kv,selected,exp):
    from .ordered import div
    n=len(q)
    history=len(kv)-n
    if n<40 or history<2047 or selected.shape!=(n,2056):
        raise ValueError("expected a long continuation")
    if hasattr(torch.npu,"matmul"):
        torch.npu.matmul.allow_hf32=False
    bank=F.pad(kv,(0,0,0,1)).npu()
    out=[]
    for i in range(0,n,64):
        a=q[i:i+64]
        m=len(a)
        end=torch.arange(history+i+1,history+i+m+1)[:,None]
        s=selected[i:i+m]
        g=s[:,:2048].unflatten(1,(512,4))
        starts=g[:,:,0]
        tail=torch.arange(8)[None,:]
        if (s[:,0].min()<0 or (starts%4).any() or (starts.diff()<=0).any()
                or (g.diff()!=1).any() or (g[:,-1,-1:]>=end).any()
                or not torch.equal(s[:,2048:],torch.where(tail<end%4,end//4*4+tail,-1))):
            raise ValueError("invalid pool selection")
        idx=F.pad(s,(0,8),value=-1)
        ii=idx.masked_fill(idx<0,len(kv)).long().npu()
        keys=bank.index_select(0,ii.flatten()).view(m,2064,512)
        # BF16 inputs, FP32 dot products before applying the mask.
        score=torch.bmm(a.contiguous().npu(),keys.transpose(1,2),out_dtype=torch.float32).cpu()
        score.masked_fill_((idx<0)[:,None,:],-torch.inf)
        score.mul_(1./16.)
        e=exp(score-score.amax(2,keepdim=True))
        blocks=_whole64(F.pad(e,(0,48)).unflatten(2,(-1,64)))
        total=_whole64(F.pad(blocks,(0,31)))
        prob=div(e,total[:,:,None].expand_as(e))
        values=torch.bmm(prob.npu(),keys.float()).cpu()
        finite("continued PV",values)
        out.append(values.bfloat16())
    return torch.cat(out)
