"""TP4 timings and guard checks with one real projection and four distinct inputs."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from .front import Front, Exchange, BF, H
from .links_test import register
from .projection_tp import stream_projection
from .protocol import Request, Batch
from .runtime import devices, execute, Program
from .snapshot import compare
from .weights import Weights


def setup(d, weight, e, size):
    p = Front(d, weight, size, 1, e)
    w = p.w("self_attn.o_proj.weight")
    local = d.alloc(size*H*2)
    outs = [d.alloc(size*H*2) for _ in range(4)]
    gen = torch.Generator().manual_seed(311+d.rank)
    for i, out in enumerate(outs):
        src = d.put(torch.randn(size, 2048, generator=gen).bfloat16())
        dest = p.local("attn")
        if i == 0:
            p.linear("o_proj", src, w, y=dest)
            p.ops[0][12], p.ops[0][30] = local, 1024
        else:
            proj = p.ops[0].copy()
            proj[1], proj[3] = src, dest
            p.ops.append(proj)
            p.labels.append("0.o_proj")
        p.add("stage_copy", 38, local, dest)
        p.ops[-1][30] = 1024
        p.reduce("attn", dest)
        p.ops[-1][14] = out
    p.labels = [str(j//3)+"."+s for j,s in enumerate(p.labels)]
    return p, local, outs


def run(ranks, sizes):
    # Always leave at least one whole row behind every valid interval.
    limit = max(1024, max(sizes))
    size = limit+1
    e = Exchange(ranks, size)
    register(ranks,e,limit)
    weights = Weights()
    plans = [setup(d, weights, e, size) for d in ranks]
    guard = torch.full((size,H), -107.,dtype=BF)
    epochs = 0
    for n in sizes:
        batch = Batch(0,(Request(0,1,0,n,False,True),))
        results = {}
        repeats = 5 if n in (1024,2048,4096,8192) else 1
        for overlap in (False,True):
            programs = []
            for d,(base, local, outs) in zip(ranks,plans):
                for ptr in (*outs,local,*(b[d.rank] for b in e.values)):
                    d.put(guard, ptr)
                for b in e.parts:
                    d.put(guard[:,:H//4], b[d.rank])
                p = Program(d)
                p.ops,p.labels = (stream_projection(base.ops,base.labels) if overlap
                                  else (base.ops,base.labels))
                p.freeze([batch.graph])
                p.bind([batch]*repeats)
                programs.append(p)
            reports = execute(programs)
            epochs += 4*repeats
            e.check(ranks,epochs)
            times = [max(rank[i]["end"]-rank[i]["start"] for rank in reports)/200
                     for i in range(repeats)]
            print(n, "stream" if overlap else "serial", "first_us", times[0],
                  "warm_us",times[1:],"median_us",median(times[1:]) if repeats>1 else None,flush=True)
            def check(key, x):
                compare(n,0,"guard "+str(key),guard[n:],x[n:])
                if overlap:
                    compare(n,0,str(key),results[key],x)
                else:
                    results[key]=x
            cut = n//512*128 if overlap and n>=1024 else 0
            for d,(_, local, outs) in zip(ranks,plans):
                r=d.rank
                for i,ptr in enumerate(outs):
                    check(("output",r,i), d.get(ptr,guard.shape))
                x=d.get(local,guard.shape)
                check(("local",r),x)
                if n<1024:
                    compare(n,0,"unused local",guard,x)
                for slot in range(2):
                    peer=d.get(e.values[slot][r],guard.shape)
                    check(("peer",r,slot),peer)
                    if slot==1 and n>=1024:
                        compare(n,0,"copy",x,peer)
                    part=guard[:,:H//4].clone()
                    for lo,hi in ((0,cut),(cut,n)):
                        if hi==lo:
                            continue
                        exp=results[("output",0,slot+2)][lo:hi]
                        part[lo:hi]=(exp.reshape(4,hi-lo,H//4)[r] if hi-lo>=4096
                                     else exp.chunk(4,1)[r])
                    compare(n,0,"part",part,d.get(e.parts[slot][r],part.shape))
            if not overlap:
                for i in range(4):
                    for r in range(1,4):
                        compare(n,0,"all ranks",results["output",0,i],results["output",r,i])
                for s in range(2):
                    vals=[results["peer",r,s][:n].float() for r in range(4)]
                    compare(n,0,"rank order",sum(vals).bfloat16(),results["output",0,s+2][:n])
        print(n,"four outputs, local, both slots, shards, guards exact",flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--library",type=Path,default=Path("build/libglm_mega.so"))
    ap.add_argument("--shapes",type=int,nargs="+",default=[1023,1024,1537,2048,4096,8192])
    args=ap.parse_args()
    print("library",sha256(args.library.read_bytes()).hexdigest(),flush=True)
    with devices(args.library) as group:
        run(group,args.shapes)
