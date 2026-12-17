"""Probe mutually exclusive attention writes at shape and history boundaries."""
import torch

from . import causal, decoded
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .resident import specialize
from .snapshot import compare


def probe(d,b):
    n=b.n
    kv=[]
    pages=[]
    selected=torch.full((n,2056),-1,dtype=torch.int32)
    golden=torch.empty(n,16,512,dtype=torch.bfloat16)
    base=0
    for slot,r in enumerate(b.requests):
        start=len(kv)
        width=(r.end+127)//128
        kv.extend([slot+1]*width)
        pages.append(list(range(start,start+width))+[-1]*(17-width))
        for row in range(r.length):
            end=r.history+row+1
            count=min(end,2048)
            selected[base+row,:count]=torch.arange(count)
            if end>2048:
                last=end//4*4
                selected[base+row,2048:2048+end-last]=torch.arange(last,end)
        golden[base:base+r.length].fill_(slot+1)
        base+=r.length
    q=d.put(torch.zeros_like(golden))
    v=d.put(torch.tensor(kv,dtype=golden.dtype)[:,None,None].expand(-1,128,512))
    ptr=d.put(torch.tensor(pages,dtype=torch.int32))
    idx=d.put(selected)
    empty=torch.full((b.graph+1,16,512),-17.,dtype=golden.dtype)
    dst=[d.put(empty) for _ in range(3)]
    p=Program(d)
    p.add("sparse",21,q,v,idx,ptr,17,dst[0])
    scores=d.alloc(max(16*n*2064,16*n*n)*4)
    vt=d.alloc(min(n,64)*512*2064*4)
    causal.emit(p,"prompt",q,v,ptr,17,scores,vt,dst[1])
    decoded.emit(p,"decode",q,v,idx,ptr,17,scores,vt,dst[2])
    for op in p.ops:
        op[28]=1
    p.ops,p.labels=specialize(p,b.graph)
    p.freeze([b.graph])
    p.bind([b])
    execute([p])
    pick=1 if causal.eligible(b) else 2 if decoded.eligible(b) else 0
    for branch,buf in enumerate(dst):
        expected=empty.clone()
        if pick==branch:
            expected[:n]=golden
        compare(b.batch_id,3,f"branch {branch}",expected,d.get(buf,expected.shape))
    print(b.mode,n,b.graph,"history",[r.history for r in b.requests],"exclusive writer",pick,flush=True)


def main():
    def dec(i,h):
        return Request(i,1,h,1,True,False)
    def prompt(n,h=0):
        return Request(3,1,h,n,False,True,h)
    with devices() as (d,):
        for i,req in enumerate([(prompt(127),),(prompt(128),),(prompt(129),),(prompt(128,4),),
                                (dec(0,2048),prompt(127)),(dec(0,2046),),(dec(0,2047),),
                                (dec(0,2048),dec(1,1)),(dec(0,2048),dec(1,2049)),
                                tuple(dec(j,2048) for j in range(3))]):
            probe(d,Batch(i,req))


if __name__=="__main__":
    main()
