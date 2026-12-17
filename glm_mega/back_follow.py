"""Keep original PP0 publications immutable when PP1 changes the next token.

The replacement is an independent PP0 reference, never a measured publication.
Only the affected *step* is replayed from the saved, ordered PP0 state.  Rows
whose input did not change must still match all four original boundary fields.
"""
import os

import torch

from .attention import attention
from .back_owners import packed
from .front_reference import _scatter
from .int_mm import DotProduct
from .ordered import replay
from .protocol import Batch, Boundary, Feedback
from .recurrent import recurrent
from .snapshot import compare, read, write


def next_ids(path,source,b,old):
    prev,data,_=read(path/f"back-{source}.safetensors",
                     include=("samples","control").__contains__)
    ack=Feedback.unpack(prev,bytes(data["control"]),bytes(data["samples"]))
    commits={(c.request_id,c.generation,c.position):c for c in ack.commits}
    ids=old.clone()
    cursor=0
    for r in b.requests:
        if r.decode:
            c=commits[r.request_id,r.generation,r.history]
            if c.finished or c.token is None:
                raise ValueError("continued a completed owner")
            ids[b.row_map.index(cursor)]=c.token
        cursor+=r.length
    return prev,ids


def _continued(meta,file,verified,source,changed):
    return dict(meta,verified_shards=[verified[f"shard.{r}"] for r in range(4)],
                follow=dict(file=file.name,source_step=source,changed=changed,
                            origin="ordered PP0 reference"))


def restore(path,b,parts,meta):
    file=path/f"follow-{b.batch_id}.safetensors"
    if not file.exists():
        return parts,meta
    verified={}
    other,new,info=read(file,verified=verified)
    if b!=other or info["config"]!=meta["config"] or info["front"]!=meta["library_sha256"]:
        raise ValueError("reference continuation is for another publication")
    _,ids=next_ids(path,info["source_step"],b,parts["input"])
    compare(b.batch_id,0,"feedback input",ids,new["input"])
    if set(new)!=set(parts) or info["original"]!=meta["verified_shards"]:
        raise ValueError("changed original PP0 publication")
    return new,_continued(meta,file,verified,info["source_step"],info["changed"])


def prepare(weights,path,source,step,mapper):
    from .back_reference import field_views, handoff
    b,parts,meta,cpu=handoff(path,step)
    if "follow" in meta:
        # restore has already checked the sampled input against this source.
        if meta["follow"]["source_step"]!=source:
            raise ValueError("unexpected source for continuation")
        return b,parts,meta,cpu
    prev,ids=next_ids(path,source,b,parts["input"])
    same=ids==parts["input"]
    if same.all():
        return b,parts,meta,cpu
    original=[parts[f"shard.{r}"] for r in range(4)]
    boundary,work,g2=replay_changed(weights,path,source,step,mapper,prev,b,ids,same,meta,lambda *args:None)
    if g2:
        # Rows 0..61 fall entirely in the first 2048-row quarter of
        # every field. Keep the original mmap and all prompt bytes intact.
        stable=same[:work.n]
        new=parts.copy()
        first=new["shard.0"]=original[0].clone()
        for k,quarter in field_views(first,b.n):
            value=getattr(boundary,k)
            rows=quarter[:value.numel()].view_as(value)
            compare(step,23,k,rows[stable],value[stable])
            rows.copy_(value)
    else:
        before=Boundary.unpack(original)
        for k,v in vars(boundary).items():
            compare(step,23,k,getattr(before,k)[same],v[same])
        new={f"shard.{r}":v.clone() for r,v in enumerate(boundary.pack())}
    new["input"]=ids
    changed=(~same).nonzero().flatten().tolist()
    out=path/f"follow-{step}.safetensors"
    verified=write(out,b,new,source_step=source,changed=changed,config=meta["config"],
                   front=meta["library_sha256"],original=meta["verified_shards"])
    os.chown(out,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
    print(path.name,step,"PP0 ordered continuation, changed input rows",changed,flush=True)
    return b,new,_continued(meta,out,verified,source,changed),cpu



def replay_changed(weights,path,source,step,mapper,prev,b,ids,same,meta,check):
    """Restore the real ordered predecessor and replay only the dependent block."""
    g2=(path.name,source,step)==("G2",63,64)
    if not g2 and (path.name not in ("G6-11","G6-14","G3") or source!=0):
        raise ValueError("unsupported continuation")
    prior,data,info=read(path/"cab1f8b5-finish"/f"ordered-{source}.safetensors",
                          include=lambda k:k.endswith((".conv",".vk")) or
                          k.startswith("0.") and len(k.split("."))==4)
    if prev!=prior or info["source"]!=meta["config"]:
        raise ValueError("PP0 prefix mismatch")
    state={}
    _scatter(prior,data,state)
    work=b
    options={}
    if g2:
        from .ordered_pool import select
        # The prompt belongs to another owner and carries no sampled input.
        # Keep its measured 8130 rows, recompute the 62 independent decodes.
        work=Batch(step,b.requests[:-1])
        if b.n!=8192 or work.n!=62 or not same[work.n:].all() or b.row_map!=tuple(range(b.n)):
            raise ValueError("unexpected G2 continuation")
        options.update(retained_mixed=b,select_impl=select)
    with DotProduct():
        boundary=replay(weights,work,ids[:work.n],state,24,check,rank_map=mapper,
                        recur=recurrent,attention_impl=attention,
                        owner_kda=packed if len(work.requests)>1 else None,**options)
    return boundary,work,g2
