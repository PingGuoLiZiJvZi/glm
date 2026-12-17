"""Replay leading decode panels and one or two irregular causal tails.

Reuse mixed_test and decoded_test fixtures with shuffled physical pages.
Both the full vector calculation and the segmented calculation run in one
launch, interleaved across six repetitions.
"""
import argparse
from pathlib import Path
from statistics import median
import torch
from safetensors.torch import load_file
from glm_mega import decoded
from glm_mega.protocol import Batch,Request
from glm_mega.runtime import Program,devices,execute
from glm_mega.snapshot import compare

def trial(d,dec,pr,lengths,ends):
    prefix = len(ends)
    b=Batch(0,tuple([Request(i,1,end-1,1,True,False) for i,end in enumerate(ends)]
                   +[Request(prefix+i,1,0,n,False,i+1<len(lengths)) for i,n in enumerate(lengths)]))
    table=dec['pages'].clone()
    first_slot=len(table)-1
    if len(lengths)==2:
        table=torch.cat((table,torch.full_like(table[:1],-1)))
    tails=[]
    for i,L in enumerate(lengths):
        tail=torch.full((128,512),torch.nan,dtype=torch.bfloat16)
        tail[:L]=pr['kv'][:L]
        tails.append(tail)
        table[0 if i==0 else first_slot+1,0]=len(dec['kv'])+i
    kv=d.put(torch.cat((dec['kv'],torch.stack(tails))))
    pg,stride=d.put(table),table.size(1)
    def cat(k,ref=None):
        return torch.cat([dec[k][:prefix]]+[pr[ref or k][:L] for L in lengths])
    q,idx=(d.put(cat(k)) for k in ('q','selected'))
    refs=[cat('old'),cat('out','old')]
    p=Program(d)
    big=d.alloc(prefix*512*2064*4)
    small=d.alloc(prefix*16*2064*4)
    outs=[]
    for i in range(6):
        for j in range(2):
            dst=d.put(torch.full((b.graph+2,8192),-79,dtype=torch.bfloat16))
            outs.append((dst,refs[j]))
            start=len(p.ops)
            p.add(f'{i}.{j}.sparse',21,q,kv,idx,pg,stride,dst+16384)
            if j:
                decoded.emit(p,f'{i}.{j}',q,kv,idx,pg,stride,small,big,dst+16384)
                for op in p.ops[start:]: op[28]=1
    p.freeze([b.graph])
    p.bind([b])
    addr=int(d.get(p.queue,(1,16),torch.int64)[0,0])
    rows=d.get(addr,(len(b.requests),8),torch.int32)
    rows[:prefix,3]=torch.arange(first_slot,first_slot-prefix,-1)
    rows[prefix,3]=0
    d.put(rows,addr)
    ticks=execute([p])[0][0]['ticks']
    for dst,ref in outs:
        got=d.get(dst,(b.graph+2,8192),torch.bfloat16)
        if (got[0]!=-79).any() or (got[b.n+1:]!=-79).any():
            raise ValueError('guard overwritten')
        compare(b.n,3,'out',ref.flatten(1),got[1:b.n+1])
    times=[[sum(t for k,t in ticks.items() if k.startswith(f'{i}.{j}.'))/50 for i in range(6)] for j in range(2)]
    print('exact',b.n,prefix,lengths,'us',times,'medians',*(median(t[1:]) for t in times),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library",type=Path,default=Path("build/libglm_mega.so"))
    parser.add_argument("--edge-only",action="store_true")
    args=parser.parse_args()
    with devices(args.library) as (d,):
        pr=load_file("/runs/mixed-128.safetensors")
        if not args.edge_only:
            dec=load_file("/runs/mixed-decoded.safetensors")
            for ls in ((33,),(95,),(17,80)):
                trial(d,dec,pr,ls,[4097]*32)
        dec=load_file("/runs/decoded-D64.safetensors")
        trial(d,dec,pr,(1,),[4096+i%4 for i in range(63)])
