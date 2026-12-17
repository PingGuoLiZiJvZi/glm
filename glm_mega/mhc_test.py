"""Single-op delay and exact regression check against a saved mixed-kernel build."""
import argparse
import statistics
from pathlib import Path

import torch

from .protocol import Batch, Request
from .runtime import Program,devices,execute
from .snapshot import compare,read
from .weights import Weights,PREFIX


def trial(d,w,batch,data,geometries):
    def put(k):
        return d.put(data["trace.3.attn."+k][:batch.n])
    x=[put(k) for k in ("output","residual","post","comb")]
    def weight(k):
        return w.get(PREFIX+"layers.3."+k,0,runtime=True)
    params=[d.put(weight(k)) for k in ("ffn_hc.scale","ffn_hc.base","post_attention_layernorm.weight")]
    fn=weight("ffn_hc.fn")
    p=Program(d)
    geom=[(4096,torch.bfloat16),(16384,torch.bfloat16),(4,torch.float32),(16,torch.float32)]
    scratch=d.alloc(25*32*batch.n)
    outputs=[]
    for i,flag in enumerate(geometries):
        dst=[d.alloc(width*batch.n*dtype.itemsize) for width,dtype in geom]
        p.add(str(i),11,*x,d.put(fn),*params,*dst,scratch if flag else 0)
        outputs.append(dst)
    p.freeze([batch.graph])
    p.bind([batch])
    report=execute([p])[0][0]
    us=[t/50 for t in report["ticks"].values()]
    def get(i):
        return [d.get(addr,(batch.n,width),dtype) for addr,(width,dtype) in zip(outputs[i],geom)]
    for j in range(1,len(outputs)):
        for field,a,b in zip(("pre","residual","post","comb"),get(0),get(j)):
            compare(batch.batch_id,3,field,a,b)
    print("mHC",batch.n,"first us",us[0],"median us",
          {v:statistics.median(t for t,flag in zip(us[1:],geometries[1:]) if v==flag)
           for v in sorted(set(geometries[1:]))},flush=True)
    return get(0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before",type=Path)
    parser.add_argument("--file",type=Path,default=Path("/runs/bench-mhc.safetensors"))
    parser.add_argument("--after",type=Path,default=Path("build/libglm_mega.so"))
    args=parser.parse_args()
    w=Weights()
    inputs=[read(Path(f"/runs/{directory}/{step}.safetensors"))[:2]
            for directory,step in (("natural-0",1),("natural-0",0),("P128",0))]
    from safetensors.torch import load_file,save_file
    if args.before:
        with devices(args.before) as (d,):
            data={f"{b.n}.{i}":v for b,t in inputs for i,v in enumerate(trial(d,w,b,t,[0]*5))}
            save_file(data,args.file)
        return
    data=load_file(args.file)
    baseline=[[data[f"{b.n}.{i}"] for i in range(4)] for b,_ in inputs]
    with devices(args.after) as (d,):
        for (b,t),ref in zip(inputs,baseline):
            actual=trial(d,w,b,t,[1]*5)
            for field,a,y in zip(("pre","residual","post","comb"),ref,actual):
                compare(b.batch_id,3,field,a,y)
        for n in (2,4,8):
            batch=Batch(n,tuple(Request(i,1,21,1,True,False) for i in range(n)))
            trial(d,w,batch,inputs[1][1],[0,1,0,1,0,1,0])


if __name__=="__main__":
    main()
