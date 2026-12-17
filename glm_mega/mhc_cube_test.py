"""Check split projections, post and pre at the actual layer 3 FFN input."""
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file

from .cube import emit_hc, pack_hc
from .protocol import Batch,Request
from .runtime import Program,devices,execute
from .snapshot import read,compare


def trial(d,source,t,n):
    p=Program(d)
    pre=[d.put(source[f"trace.3.attn.{k}"][:n]) for k in ("output","residual","post","comb")]
    params=[d.put(t[k]) for k in ("fn","scale","base","norm")]
    expected=[t[f"{n}.{key}"] for key in ("pre","post","comb")]
    expected.insert(1,t["flat"][:n])
    outputs=[d.alloc(v.nbytes) for v in expected]
    partial=d.alloc(n*512*4)
    scratch=d.alloc(8*200*4)
    for i in range(5):
        p.add(f"trial{i}",11,*pre,*params,*outputs,scratch)
        emit_hc(p,len(p.ops)-1,outputs,d.put(pack_hc(t["fn"].bfloat16())),partial,1)
    b=Batch(0,(Request(0,1,0,n,False,True),))
    p.freeze([b.graph])
    p.bind([b])
    times=execute([p])[0][0]["ticks"]
    pieces=[[times[f"trial{i}."+label]/50 for label in ("post","partial","pre")] for i in range(5)]
    print("mHC Cube",n,"first",pieces[0],"warm medians",list(map(median,zip(*pieces[1:]))),
          "total median us",median(map(sum,pieces[1:])))
    compare(0,3,"partial",t[f"{n}.partial"],d.get(partial,(n,16,32),torch.float32))
    for name,ptr,value in zip(("pre","residual","post","comb"),outputs,expected):
        compare(0,3,name,value,d.get(ptr,value.shape,value.dtype))
    print("accumulators and outputs exact",n)


if __name__=="__main__":
    t=load_file("/runs/mhc-cube-ref.safetensors")
    source=read(Path("/runs/P128/0.safetensors"))[1]
    with devices() as (d,):
        for n in (128,21):
            trial(d,source,t,n)
