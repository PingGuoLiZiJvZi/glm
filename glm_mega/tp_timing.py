"""Exclude page setup and host launch skew from the steady TP4 comparison."""
from statistics import median
from pathlib import Path
import argparse

import torch

from .front import Exchange
from .links_test import register
from .protocol import Batch,Request
from .runtime import Program,devices,execute
from .snapshot import compare


def main(library,shapes):
    with devices(library) as ranks:
        size=max(512,max(shapes))
        e=Exchange(ranks,size)
        register(ranks,e,size)
        targets=[d.alloc(size*8192) for d in ranks]
        for d in ranks:
            d.put(torch.full((size,4096),float(d.rank+1),dtype=torch.bfloat16),e.values[0][d.rank])
        epoch=0
        for n in shapes:
            programs=[]
            repeats=16 if n<=128 else 5
            batches=[Batch(i,(Request(0,1,4096 if n==1 else 0,n,n==1,n!=1),)) for i in range(repeats)]
            for d,y in zip(ranks,targets):
                p=Program(d)
                p.add("tp",17,d.rank,*e.control,*e.values[0],*e.parts[0],y)
                p.freeze([batches[0].graph])
                p.bind(batches)
                programs.append(p)
            reports=execute(programs)
            epoch+=repeats
            e.check(ranks,epoch)
            for d,y in zip(ranks,targets):
                compare(n,"tp",str(d.rank),torch.full((n,4096),10.,dtype=torch.bfloat16),d.get(y,(n,4096)))
            us=[max(r[i]["ticks"]["tp"] for r in reports)/50 for i in range(1,repeats)]
            print(n,"us",us,"median",median(us))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--library",type=Path,default=Path("build/libglm_mega.so"))
    p.add_argument("--shapes",nargs="+",type=int,default=[1,128,512,8192])
    args=p.parse_args()
    main(args.library,args.shapes)
