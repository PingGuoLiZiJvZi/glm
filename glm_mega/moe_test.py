"""Check full MoE branches and their joint latency in one development rank."""
import argparse
from pathlib import Path
from statistics import median

import torch

from .routed import Routed, overlap_moe
from .runtime import devices,execute
from .snapshot import read,describe
from .weights import Weights


def pipeline_trial(p, original, batch, expected, name, iterations):
    """Replay the same workspace and weights, with a fresh result per pass."""
    d=p.dev
    width=len(original[0])
    shape=(iterations,batch.n,4096)
    sentinel=torch.full(shape,-1024.,dtype=torch.bfloat16)
    results=d.alloc(sentinel.nbytes)
    times=[]
    for pipeline in (False,True):
        ops,labels=overlap_moe(*original,pipeline=pipeline)
        if ops[-1][0]!=26:
            raise ValueError("missing final combine")
        p.ops,p.labels=[],[]
        for i in range(iterations):
            for cmd,label in zip(ops,labels,strict=True):
                op=cmd.copy()
                op[31]=batch.graph
                if op[0]==26:
                    op[9]=results+i*batch.n*4096*2
                p.ops.append(op)
                p.labels.append(f"{i}.{label}")
        p.freeze([batch.graph])
        p.bind([batch])
        # Clear stale results before each schedule, including the aliased
        # expert up/down buffer and the shared input/output token scales.
        for (_,size,dtype),ptr in p.buffers.items():
            d.put(torch.full(size,-17,dtype=dtype),ptr)
        d.put(sentinel,results)
        trace=execute([p])[0][0]
        ticks=list(trace["ticks"].values())
        if len(ticks)!=iterations*width or sum(ticks)!=trace["end"]-trace["start"]:
            raise ValueError("incomplete MoE trace")
        times.append([sum(ticks[i:i+width])/50 for i in range(0,len(ticks),width)])
        for i,y in enumerate(d.get(results,shape)):
            if describe(y)!=expected[name+"merged"]:
                raise ValueError(f"incorrect {name}merged pipeline={pipeline} iteration={i}")
        for key in ("ids","prob","hits","table","shared","down","expert_down","expert_activation"):
            tag={"expert_down":"group"+str(torch.int32),
                 "expert_activation":"group"+str(torch.int8)}.get(key,key)
            dims=expected[name+key][0]
            ptr,dtype=next((v,dt) for (k,sz,dt),v in p.buffers.items()
                           if k==tag and sz[1]==dims[1])
            if dims[0]:
                if describe(d.get(ptr,dims,dtype))!=expected[name+key]:
                    raise ValueError(f"incorrect {name}{key} pipeline={pipeline}")
            elif (d.get(ptr,(1,dims[1]),dtype)!=-17).any():
                raise ValueError(f"write on empty {name}{key} pipeline={pipeline}")
    med=[median(t[1:]) for t in times]
    print("M",batch.n,"layer",p.layer,"rank",p.r,"hits",expected[name+"expert_up"][0][0],
          "us current / pipeline first",[t[0] for t in times],"repeat",[t[1:] for t in times],
          "median",med,"delta",round(med[1]-med[0],2),"exact",flush=True)


def trial(d,w,layer,rank,sources,iterations,pipeline=False):
    # Share weights, intermediate buffers, and graph limits across the pair.
    p=Routed(d,w,128,1)
    p.r=rank
    p.layer=layer
    x=d.alloc(128*4096*2)
    y=p.moe(x,overlap=False)
    original=p.ops,p.labels
    if pipeline:
        for batch,tensors,meta in sources:
            d.put(tensors[f"{layer}.ffn.pre"],x)
            pipeline_trial(p,original,batch,meta["events"],f"{rank}.{layer}.",iterations)
        return
    concurrent=overlap_moe(*original)
    plans=[]
    for ops,labels in (original,concurrent):
        p.ops,p.labels=ops,labels
        p.freeze([1,128])
        plans.append((ops,labels,p.plan))
    for batch,tensors,meta in sources:
        expected=meta["events"]
        name=f"{rank}.{layer}."
        h=expected[name+"expert_up"][0][0]
        d.put(tensors[f"{layer}.ffn.pre"],x)
        times=[]
        p.bind([batch]*iterations)
        for ops,labels,plan in plans:
            p.ops,p.labels,p.plan=ops,labels,plan
            d.put(torch.full((batch.n,4096),-1024.,dtype=torch.bfloat16),y)
            traces=execute([p])[0]
            ticks=[(q["end"]-q["start"])/50 for q in traces]
            times.append(median(ticks[1:]))
            if describe(d.get(y,(batch.n,4096)))!=expected[name+"merged"]:
                raise ValueError(f"incorrect merged rank {rank} rows {batch.n} layer {layer}")
            for tag in ("ids","prob","hits","table"):
                ptr=next(v for (k,shape,dtype),v in p.buffers.items() if k==tag)
                shape=expected[name+tag][0]
                t=d.get(ptr,shape,torch.float32 if tag=="prob" else torch.int32)
                if describe(t)!=expected[name+tag]:
                    raise ValueError(f"incorrect {name}{tag}")
        print("M",batch.n,"layer",layer,"rank",rank,"hits",h,"median us serial / overlapped",
              times,"delta",round(times[1]-times[0],2),"exact",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,default=Path("build/libglm_mega.so"))
    parser.add_argument("--iterations",type=int,default=7)
    parser.add_argument("--pipeline",action="store_true",
                        help="compare the existing overlap with interleaved shared and expert projections")
    args=parser.parse_args()
    if args.iterations<2:
        parser.error("--iterations must include a first pass and at least one repeat")
    w=Weights()
    refs=[read(Path(f"/runs/{path}.safetensors")) for path in ("P128/ordered-0","D1/ordered-1")]
    with devices(args.library) as (d,):
        cases=((3,0),(5,3),(9,1))
        if args.pipeline:
            cases+=((11,1),)
        for layer,rank in cases:
            trial(d,w,layer,rank,refs,args.iterations,args.pipeline)


if __name__=="__main__":
    main()
