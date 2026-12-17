from pathlib import Path
from statistics import median
import torch
from glm_mega.front import Front, Exchange, BF, H
from glm_mega.links_test import register
from glm_mega.weights import Weights
from glm_mega.protocol import Batch, Request
from glm_mega.snapshot import compare
from glm_mega.runtime import devices, Program, execute
from glm_mega.tp_post import bind_short_post

def test(ranks):
    gen=torch.Generator().manual_seed(7465)
    w=Weights()
    e=Exchange(ranks,129)
    register(ranks,e,128)
    plans=[]
    total=0
    size=9
    def rnd(cols):
        return torch.randn(size,cols,generator=gen)
    prior=[rnd(4*H).to(BF),rnd(4).sigmoid(),rnd(16).view(-1,4,4).softmax(1).flatten(1)]
    guard=torch.full((size,H),-3.75,dtype=BF)
    for d in ranks:
        f=Front(d,w,size,1,e)
        for bank in e.values:
            d.put(rnd(H).bfloat16(),bank[d.rank])
        state=[f.scratch(field,width,t.dtype) for field,width,t in zip(
            ('residual','post','comb'),(4*H,4,16),prior)]
        hidden=f.scratch('tp_output',H)
        targets=[]
        for i in range(10):
            f.layer=i
            y=f.reduce('ffn',f.local('ffn'))
            assert y==hidden
            f.labels[-1]=str(i)+".tp"
            pre,*others=f.mhc([y,*state],'attn')
            assert others==state
            targets.append(d.alloc(guard.nbytes))
            f.ops[-1][9]=targets[-1]
        plans.append((f,state,hidden,targets))
    for n in (1,2,3,4,5,8):
        b=Batch(0,tuple(Request(i,1,4096,1,True,False) for i in range(n)))
        repeats=7 if n in (1,2,4,8) else 1
        ref=None
        for merged in (False,True):
            programs=[]
            for d,(base,state,y,out) in zip(ranks,plans):
                for ptr,t in zip(state,prior):
                    d.put(t,ptr)
                for ptr in [y,*out]:
                    d.put(guard,ptr)
                p=Program(d)
                p.ops,p.labels=(bind_short_post(base.ops,base.labels) if merged else
                                ([op.copy() for op in base.ops],base.labels))
                for op in p.ops:
                    op[31]=b.graph
                p.freeze([b.graph])
                p.bind([b]*repeats)
                programs.append(p)
            logs=execute(programs)
            total+=10*repeats
            e.check(ranks,total)
            times=[max(r[i]["end"]-r[i]["start"] for r in logs)/500 for i in range(repeats)]
            print(n,merged,"us",times,"warm_median",median(times[1:]) if repeats>1 else None,flush=True)
            for d,(_,state,y,out) in zip(ranks,plans):
                vals=[]
                for ptr,t in zip(state+out,prior+[guard]*len(out)):
                    value=d.get(ptr,t.shape,t.dtype)
                    compare(n,0,"guard",t[n:],value[n:])
                    vals.append(value)
                if ref is None:
                    ref=vals
                else:
                    for i,(expected,actual) in enumerate(zip(ref,vals)):
                        compare(n,0,f"{merged} rank{d.rank} state/pre {i}",expected,actual)
                hidden=d.get(y,guard.shape)
                compare(n,0,"hidden guard",guard[n:],hidden[n:])
                if merged:
                    compare(n,0,"unused hidden",guard,hidden)
            print(n,merged,"all outputs, state, guards exact",flush=True)


if __name__ == "__main__":
    with devices(Path("build/libglm_mega.so")) as group:
        test(group)
