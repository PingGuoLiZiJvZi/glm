"""Compare independent and combined BF16 projections on one physical rank."""
from statistics import median
from pathlib import Path

import torch
from .front import Front,BF
from .weights import Weights
from .protocol import Batch,Request
from .runtime import devices,execute
from .snapshot import compare


class Guard(Front):
    def scratch(self,key,width,dtype=BF,rows=None):
        assert dtype==BF and rows is None
        return self.dev.put(torch.full((self.size+2,width),-437.,dtype=BF))+width*2


def trial(d,w,n,kda):
    b=Batch(0,(Request(0,1,4096 if n==1 else 0,n,n==1,n!=1),))
    p=Guard(d,w,b.graph,1)
    p.layer=0 if kda else 3
    def weight(k):
        return p.w("self_attn."+k)
    if kda:
        width=6416
        items=[("forget",weight("forget_gate.f_b_proj.weight")),("gate",weight("g_b_proj.weight"))]
    else:
        width=4096
        items=[("ik",weight("indexer.wk.weight")),("ig",weight("indexer.index_kpool_compress_gate")),
               ("iw",weight("indexer.weights_proj.weight"))]
    rng=torch.Generator().manual_seed(351+n)
    src=d.put(torch.randn(n,width,generator=rng).bfloat16())+(2*6160 if kda else 0)
    expected=[p.linear(key,src+(256*i if kda else 0),m,ldx=width)
              for i,(key,m) in enumerate(items)]
    actual=p.projections(src,items,ldx=width)
    p.freeze([b.graph])
    p.bind([b]*9)
    reports=execute([p])[0]
    split=[]
    joint=[]
    for record in reports:
        ticks=list(record["ticks"].values())
        split.append(sum(ticks[:-1])/50)
        joint.append(ticks[-1]/50)
    for (name,m),a,y in zip(items,expected,actual):
        c=m.size(0)
        def get(ptr):
            result=d.get(ptr-2*c,(b.graph+2,c))
            if (result[0]!=-437).any() or (result[n+1:]!=-437).any():
                raise ValueError("overwritten guard "+name)
            return result[1:n+1]
        compare(0,p.layer,name,get(a),get(y))
    print("KDA" if kda else "DSA",n,"exact and guards; first us",split[0],joint[0],
          "warm medians us",median(split[1:]),median(joint[1:]),flush=True)


if __name__=="__main__":
    w=Weights()
    with devices() as (d,):
        for n in (1,128,129):
            for kda in (True,False):
                trial(d,w,n,kda)
