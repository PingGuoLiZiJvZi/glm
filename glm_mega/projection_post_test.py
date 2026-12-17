"""Four-card two-range TP + post against the unfused path with in-place residuals."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import torch
from glm_mega.projection_tp_test import setup, register, Exchange, H, BF, Weights
from glm_mega.runtime import Program, devices, execute
from glm_mega.projection_tp import stream_projection
from glm_mega.protocol import Batch, Request
from glm_mega.snapshot import compare
from glm_mega.tp_post import gather_post

def run(ranks):
    sizes=(513,1023,1024,1537,2048,4096,4097,8191,8192)
    size=max(sizes)+1
    e=Exchange(ranks,size)
    register(ranks,e,size-1)
    w=Weights()
    plans=[]
    g=torch.Generator().manual_seed(754)
    prior=torch.randn(size,4*H,generator=g).bfloat16()
    post=torch.rand(size,4,generator=g)
    comb=torch.randn(size,4,4,generator=g).softmax(1).flatten(1)
    fill=torch.full((size,H),-107.,dtype=BF)
    for d in ranks:
        base,local,outs=setup(d,w,e,size)
        ops,labels=stream_projection(base.ops,base.labels)
        x,a,c=map(d.put,(prior,post,comb))
        p=Program(d)
        for op,label,y in zip(ops,labels,outs,strict=True):
            p.ops.append(op)
            p.labels.append(label)
            p.add(label+".post",28,y,x,a,c,0,0,0,0,0,x)
            p.ops[-1][30]=128
        plans.append((p,x,local,outs))
    epochs=0
    for n in sizes:
        batch=Batch(0,(Request(0,1,0,n,False,True),))
        repeat=6 if n in (1024,2048,4096,8192) else 1
        expected=None
        shards={}
        for fused in (False,True):
            programs=[]
            for d,(base,x,local,outs) in zip(ranks,plans):
                for ptr in (*outs,local,*(b[d.rank] for b in e.values)):
                    d.put(fill[:n+1],ptr)
                for bank in e.parts:
                    d.put(fill[:n+1,:H//4].contiguous(),bank[d.rank])
                d.put(prior[:n+1],x)
                p=Program(d)
                p.ops,p.labels=(gather_post(base.ops,base.labels,batch.graph) if fused else
                                ([op.copy() for op in base.ops],base.labels))
                for op in p.ops:
                    op[31]=batch.graph
                p.freeze([batch.graph])
                p.bind([batch]*repeat)
                programs.append(p)
            logs=execute(programs)
            epochs+=4*repeat
            e.check(ranks,epochs)
            times=[max(r[i]["end"]-r[i]["start"] for r in logs)/200 for i in range(repeat)]
            print(n,fused,"first_us",times[0],"warm",times[1:],"median_us",
                  median(times[1:]) if repeat>1 else None,flush=True)
            for d,(base,x,local,outs) in zip(ranks,plans):
                result=d.get(x,(n+1,4*H))
                compare(n,0,"guard",prior[n],result[n])
                if expected is None:
                    expected=result
                    assert not torch.equal(prior[:n],expected[:n])
                else:
                    compare(n,0,"residual",expected,result)
                for i,y in enumerate(outs):
                    out=d.get(y,(n+1,H))
                    compare(n,0,"hidden guard",fill[n],out[n])
                    if fused and (n<4096 or not n%4):
                        compare(n,0,"unused hidden",fill[:n],out[:n])
                    else:
                        assert not torch.equal(out[:n],fill[:n])
                for b,ptr in enumerate((local,*(v[d.rank] for v in e.values),*(v[d.rank] for v in e.parts))):
                    width=H if b<3 else H//4
                    out=d.get(ptr,(n+1,width))
                    compare(n,0,"guard",fill[n,:width],out[n])
                    if not fused:
                        shards[d.rank,b]=out
                    else:
                        compare(n,0,"slot",shards[d.rank,b],out)
        print(n,"all ranks, slots, residual and guards exact",flush=True)

if __name__ == "__main__":
    lib=Path("build/libglm_mega.so")
    print("library",sha256(lib.read_bytes()).hexdigest(),flush=True)
    with devices(lib) as ranks:
        run(ranks)
