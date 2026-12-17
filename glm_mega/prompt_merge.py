"""Join a frozen mixed decode prefix to its independently replayed prompt."""
import torch

from .back_record import reference_digest
from .budget import old_positions, reference_budget
from .joint_prompt import file, order
from .protocol import Batch, Boundary, Feedback
from .snapshot import describe, fingerprint, read


def visible_history(req,selected):
    """Count J over disjoint requests. All prompt rows are in owner order."""
    prefix=len(req)-1
    total=old_positions(req[:-1],selected[:prefix])
    history,count=req[-1]
    if not history:
        return total
    x=selected[prefix:]
    if history<2047 or x.shape!=(count,2056):
        raise ValueError("unexpected continuation selection")
    # A query after a full window has 512 complete four-key pools plus
    # the 0..3 causal tail. Count distinct old positions, even if a prompt
    # begins in a partly filled pool. Sentinels and new positions share bin 0.
    end=torch.arange(history+1,history+count+1)[:,None]
    pools=x[:,:2048].reshape(count,512,4)
    start=pools[:,:,0]
    j=torch.arange(8)[None,:]
    if (start.min()<0 or (start%4).any() or (start.diff()<=0).any()
            or (pools.diff()!=1).any() or (pools[:,-1,-1:]>=end).any()
            or not torch.equal(x[:,2048:],torch.where(j<end%4,end//4*4+j,-1))):
        raise ValueError("invalid causal pool selection")
    seen=torch.zeros(history+1,dtype=torch.bool)
    for chunk in x.split(256):
        bins=torch.where(chunk<history,chunk+1,0)
        seen.scatter_(0,bins.long().flatten(),True)
    return total+int(seen[1:].sum())


def _replace(prefix,old,new,count):
    result=dict(old)
    for k,x in new.items():
        parts=k.split(".")
        if len(parts)==4:
            if parts[0]!="0" or parts[3]!="0" or parts[2] not in ("kv","tail","pools"):
                raise ValueError(f"invalid prompt DSA key {k}")
            for rank in range(4):
                result[f"{rank}.{parts[1]}.{parts[2]}.{prefix}"]=x
        elif parts[-1] in ("ids","prob","selected","conv","vk","hidden","logits"):
            source=old[k]
            if (x.dtype!=source.dtype or x.shape[1:]!=source.shape[1:] or len(x)+prefix!=len(source)
                    or (parts[-1] in ("conv","vk") and len(source)!=count)):
                raise ValueError(f"invalid prompt splice {k}")
            result[k]=torch.cat((source[:prefix],x)) if prefix else x
    return result


def merge_prompt(root,name,step,sender,record,original):
    b,ids,shards,prior,expected,info,cpu=record
    p=len(b.requests)-1
    req=b.requests[-1]
    if (b!=sender[0] or b.batch_id!=step or req.decode or
            b.n!=p+req.length or b.row_map!=tuple(range(b.n))
            or not all(r.decode for r in b.requests[:-1])):
        raise ValueError("expected one trailing prompt after one-row decode owners")
    work=Batch(step,(req,))
    new=[]
    sources=[]
    boundary=None
    for side in (0,1):
        path=file(root,name,step,side)
        batch,patch,tag=read(path,include=lambda k: not k.startswith("first.") and not k.endswith(".router"))
        parent=reference_digest(file(root,name,step-1,side)) if req.history else None
        if (batch!=work or tag["order"]!=order(work,side) or tag["input"]!=fingerprint(ids[p:])
                or tag["config"]!=info["config"] or tag["config"]!=sender[2]["source"]
                or tag["previous"]!=parent or tag["boundary"]!=boundary):
            raise ValueError(f"unmatched prompt reference {path}")
        if not side:
            front=Boundary.unpack([patch[f"shard.{r}"] for r in range(4)])
            boundary=[describe(x) for x in vars(front).values()]
        new.append(patch)
        sources.append(dict(file=str(path),digest=reference_digest(path),order=tag["order"]))
    # The online ranks and budgets consume no measured output from this run.
    ref=_replace(p,sender[1],new[0],p+1)
    tail=_replace(p,prior,new[1],p+1)
    if p:
        previous=Boundary.unpack(shards)
        front=Boundary(**{k:torch.cat((getattr(previous,k)[:p],x)) for k,x in vars(front).items()})
    parts=list(front.pack())
    ref.update({f"shard.{i}":v for i,v in enumerate(parts)})
    ack=Feedback.unpack(work,bytes(new[1]["control"].tolist()),bytes(new[1]["samples"].tolist()))
    joint=Feedback(step,expected.commits[:p]+ack.commits)
    joint.validate(b)
    for k,x in zip(("control","samples"),joint.pack(),strict=True):
        tail[k]=torch.tensor(list(x),dtype=torch.uint8)
    blocks=[(r.history,r.length) for r in b.requests]
    routes={}
    old={}
    for layer in range(3,45):
        side=ref if layer<24 else tail
        routes[layer]=side[f"{layer}.ids"]
        if layer%4==3:
            old[layer]=visible_history(blocks,side[f"{layer}.selected"])
    budget=reference_budget(blocks,b.y,routes,old)
    change=dict(sources=sources,decode_rows=p,inputs=fingerprint(ids),
                original_plan=original,original_feedback=[vars(c) for c in expected.commits],
                original_canonical=cpu==expected)
    source=b,ref,dict(sender[2],budget=budget)
    target=b,ids,parts,tail,joint,dict(info,budget=budget,prompt=change),cpu
    return source,target,budget
