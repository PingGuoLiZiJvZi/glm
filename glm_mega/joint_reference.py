"""Complete the five changed-input PP0 references for the online feedback path."""
import ctypes
import os
from pathlib import Path

import torch

from .back_follow import next_ids, replay_changed
from .back_prompts import NativeRanks
from .back_reference import field_views
from .device import mapping
from .snapshot import read, write, compare, fingerprint
from .weights import Weights

CHANGED=(("G6-14",1),("G6-11",1),("G6-11",3),("G3",2),("G2",64))


def complete(w,mapper,path,step):
    target=path/f"joint-{step}.safetensors"
    b,after,info=read(path/f"follow-{step}.safetensors")
    _,original,meta=read(path/"cab1f8b5-finish"/f"ordered-{step}.safetensors",include=("input",).__contains__)
    source=info["source_step"]
    prev,ids=next_ids(path,source,b,original["input"])
    compare(step,0,"actual sampled input",after["input"],ids)
    same=ids==original["input"]
    if info["changed"]!=(~same).nonzero().flatten().tolist():
        raise ValueError("wrong feedback rows")
    results={}
    def capture(i,field,rank,x):
        if field in ("conv","vk"):
            results[f"{rank}.{i}.{field}"]=x.clone()
        elif not rank:
            if field.startswith(("kv.","pools.","tail.")):
                results[f"0.{i}.{field}"]=x.clone()
            elif field in ("ids","prob","selected"):
                results[f"{i}.{field}"]=x.clone()
    out,work,g2=replay_changed(w,path,source,step,mapper,prev,b,ids,same,
                               dict(config=meta["source"]),capture)
    if g2:
        for k,quarter in field_views(after["shard.0"],b.n):
            field=getattr(out,k)
            compare(step,23,k,quarter[:field.numel()].view_as(field),field)
    else:
        for r,part in enumerate(out.pack()):
            compare(step,23,f"shard.{r}",after[f"shard.{r}"],part)
    # State deltas only. Preserve all unmodified prompt rows of G2.
    write(target,b,results,rows=work.n,owners=len(work.requests),
          input=fingerprint(ids),front=info["front"],source_step=source,
          source=meta["source"],shards=[fingerprint(after[f"shard.{r}"]) for r in range(4)])
    os.chown(target,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
    print(path.name,step,"replayed",work.n,"changed",info["changed"],"state bytes",target.stat().st_size,flush=True)


def main():
    root=Path("/runs/retained82/finish")
    jobs=[(root/name,i) for name,i in CHANGED if not (root/name/f"joint-{i}.safetensors").exists()]
    if not jobs:
        return
    import torch_npu
    if mapping(ctypes.CDLL("libascendcl.so"))!=[8]:
        raise ValueError("one isolated rank required")
    torch.npu.set_device(0)
    mapper=NativeRanks(1)
    try:
        w=Weights()
        for path,i in jobs:
            complete(w,mapper,path,i)
    finally:
        mapper.close()

if __name__=="__main__":
    main()
