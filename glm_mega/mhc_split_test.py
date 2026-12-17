"""Short-row mHC with in-place residuals, gate updates and embedding expansion."""
from pathlib import Path
import argparse
from statistics import median
import torch
from safetensors import safe_open
from safetensors.torch import save_file,load_file

from .protocol import Batch,Request,Boundary
from .runtime import devices,Program,execute
from .weights import Weights,PREFIX
from .snapshot import compare,finite


def trial(d,w,n,expand):
    with safe_open(f"/runs/D{n}/ordered-{n}.safetensors",framework="pt") as f:
        x=Boundary.unpack([f.get_tensor(f"shard.{r}") for r in range(4)])
    b=Batch(0,tuple(Request(i,1,4096,1,True,False) for i in range(n)))
    p=Program(d)
    dots=d.alloc(8*200*4)
    a=d.put(x.hidden)
    desc=[]
    for i in range(13):
        fields=[d.put(v) for v in (x.residual,x.post,x.comb)]
        dst=[d.alloc(x.hidden.nbytes),*fields]
        layer=i%4
        params=[d.put(w.get(PREFIX+f"layers.{layer}."+k,0,runtime=True))
                for k in ("attn_hc.fn","attn_hc.scale","attn_hc.base","input_layernorm.weight")]
        p.add(str(i),11,a,*([0]*3 if expand else fields),*params,*dst,dots)
        desc.append(dst)
    p.freeze([b.graph])
    p.bind([b])
    ts=[v/50 for v in execute([p])[0][0]["ticks"].values()]
    print("mHC",n,"expand",expand,"first",ts[0],"median",median(ts[1:]),"range",min(ts[1:]),max(ts[1:]),flush=True)
    first={}
    for i,dst in enumerate(desc):
        for addr,key in zip(dst,("hidden","residual","post","comb")):
            ref=getattr(x,key)
            value=d.get(addr,ref.shape,ref.dtype)
            name=f"{n}.{expand}.{i%4}.{key}"
            if name in first:
                compare(0,i,name,first[name],value)
            else:
                finite(name,value)
                first[name]=value
    return first


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before",type=Path)
    parser.add_argument("--after",type=Path,default=Path("build/libglm_mega.so"))
    parser.add_argument("--file",type=Path,default=Path("/runs/mhc-split.safetensors"))
    args=parser.parse_args()
    w=Weights()
    saved={} if args.before else load_file(args.file)
    with devices(args.before or args.after) as (d,):
        for n,expand in ((1,False),(2,False),(4,False),(8,False),(1,True)):
            for key,value in trial(d,w,n,expand).items():
                if args.before:
                    saved[key]=value
                else:
                    compare(0,0,key,saved[key],value)
    if args.before:
        save_file(saved,args.file)
    else:
        print("all 4 outputs exact for all 5 inputs")


if __name__=="__main__":
    main()
