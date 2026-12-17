"""Compare sequential and in-place TP4 to mHC post over the same two slots."""
from pathlib import Path
from statistics import median
from hashlib import sha256

import torch
from glm_mega.front import H, BF, Exchange
from glm_mega.links_test import register
from glm_mega.protocol import Batch,Request
from glm_mega.runtime import Program, devices, execute
from glm_mega.snapshot import compare
from glm_mega.tp_post import gather_post

def test(ranks):
    sizes=(21,65,96,127,128,129,4096,4097,8191,8192)
    limit=max(sizes)
    e=Exchange(ranks,limit+1)
    register(ranks,e,limit)
    generator=torch.Generator().manual_seed(8174)
    def rand(width):
        return torch.randn(limit+1,width,generator=generator)
    prior=rand(H*4).to(BF)
    post=rand(4).sigmoid()
    comb=rand(16).reshape(-1,4,4).softmax(1).flatten(1).contiguous()
    hidden=rand(H).to(BF)
    # A partial 128-row graph runs the original full mHC on its live rows.
    hc=(torch.randn((24,4*H),generator=generator), torch.ones(3), torch.zeros(24),
        torch.ones(H,dtype=BF))
    bindings=[]
    for d in ranks:
        for bank in e.values:
            d.put(rand(H).to(BF),bank[d.rank])
        bindings.append([d.put(t) for t in (hidden,prior,post,comb,*hc)] +
                        [d.alloc(128*H*2),d.alloc(128*16),d.alloc(128*64)])
    count=0
    for n in sizes:
        batch=Batch(0,(Request(0,1,0,n,False,True),))
        repeat=1 if n in (21,129,4097,8191) else 6
        expected=None
        for fused in (False,True):
            plans=[]
            for d,(y,x,a,c,*params) in zip(ranks,bindings):
                d.put(prior[:n+1], x)
                d.put(hidden[:n+1],y)
                p=Program(d)
                for slot in range(2):
                    p.add(f"tp{slot}",17,d.rank,*e.control,*e.values[slot],*e.parts[slot],y)
                    p.add(f"post{slot}",28,y,x,a,c,*params[:5],x,*params[5:])
                    p.ops[-1][30]=128
                if fused:
                    p.ops,p.labels=gather_post(p.ops,p.labels,batch.graph)
                for op in p.ops:
                    op[31]=batch.graph
                    if op[0]==28 and batch.graph==128:
                        op[30]=65
                p.freeze([batch.graph])
                p.bind([batch]*repeat)
                plans.append(p)
            traces=execute(plans)
            count+=2*repeat
            e.check(ranks,count)
            times=[max(t[i]['end']-t[i]['start'] for t in traces)/100 for i in range(repeat)]
            print(n,fused,"first",times[0],"warm",times[1:],"median",median(times[1:]) if repeat>1 else None,flush=True)
            for d,(y,x,a,c,*params) in zip(ranks,bindings):
                out=d.get(x,(n+1,4*H))
                compare(n,0,"post guard",prior[n],out[n])
                if expected is None:
                    expected=out
                    if torch.equal(expected[:n],prior[:n]):
                        raise ValueError("post not run")
                else:
                    compare(n,0,f"{fused}.{d.rank}.residual",expected,out)
                if fused:
                    live=d.get(y,(n+1,H))
                    compare(n,0,"hidden guard",hidden[n],live[n])
                    if n>=65 and (n<4096 or n%4==0):
                        compare(n,0,"unused hidden",hidden[:n],live[:n])
                    elif torch.equal(hidden[:n],live[:n]):
                        raise ValueError("expected materialized hidden for this layout")
        print(n,"both slots, all ranks and guards exact",flush=True)

if __name__=="__main__":
    lib=Path("build/libglm_mega.so")
    print("library",sha256(lib.read_bytes()).hexdigest(),flush=True)
    with devices(lib) as ranks:
        test(ranks)
