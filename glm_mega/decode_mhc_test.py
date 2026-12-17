"""Compare actual D1 decode graph descriptors, using a fixed PP0 boundary."""
import argparse
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file,save_file
from .cube import emit_hc,pack_hc
from .protocol import Boundary
from .resident import specialize
from .runtime import Program,devices,execute
from .snapshot import compare,read
from .weights import PREFIX,Weights


def measure(dev, source, w, batch, compact):
    p=Program(dev)
    args=[dev.put(getattr(source,key)) for key in ("hidden","residual","post","comb")]
    params=[w.get(PREFIX+"layers.0."+key,0,runtime=True)
            for key in ("attn_hc.fn","attn_hc.scale","attn_hc.base","input_layernorm.weight")]
    packed=dev.put(pack_hc(params[0].bfloat16()))
    params=list(map(dev.put,params))
    scratch=dev.alloc(200*4)
    partial=dev.alloc(512*4)
    dtype=[torch.bfloat16]*2+[torch.float32]*2
    widths=(4096,16384,4,16)
    outputs=[dev.alloc(n*t.itemsize) for n,t in zip(widths,dtype)]
    for i in range(48):
        p.add(str(i)+".mhc",11,*args,*params,*outputs,scratch)
        emit_hc(p,len(p.ops)-1,outputs,packed,partial,128)
    if compact:
        p.ops,p.labels=specialize(p,batch.graph)
    p.freeze([batch.graph])
    p.bind([batch]*5)
    reports=execute([p])[0]
    times=[(r["end"]-r["start"])/50 for r in reports]
    print("full 48 mHC calls",len(p.ops),"ops",times,"median us",median(times[1:]),flush=True)
    return {name:dev.get(ptr,width,t) for ptr,width,t,name in zip(
            outputs,widths,dtype,("pre","residual","post","comb"))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before",type=Path)
    parser.add_argument("--after",type=Path,default=Path("build/libglm_mega.so"))
    parser.add_argument("--file",type=Path,default=Path("/runs/bench-decode-mhc.safetensors"))
    args=parser.parse_args()
    batch,data,_=read(Path("/runs/D1/ordered-1.safetensors"))
    source=Boundary.unpack([data[f"shard.{rank}"] for rank in range(4)])
    w=Weights()
    with devices(args.before or args.after) as (d,):
        if args.before:
            expected=measure(d,source,w,batch,False)
            save_file(expected,args.file)
        else:
            expected=load_file(args.file)
        for compact in ((True,) if args.before else (False,True)):
            actual=measure(d,source,w,batch,compact)
            for name in expected:
                compare(1,0,name,expected[name],actual[name])
            print("exact",list(expected))


if __name__=="__main__":
    main()
