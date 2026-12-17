"""Isolate the first remote access, separate registration from stream launch."""
import ctypes
from time import monotonic_ns
import torch

from .front import Exchange
from .protocol import Batch,Request
from .runtime import devices,address,Program,execute,check
from .snapshot import compare


def copy_links(ranks,e,size):
    start=monotonic_ns()
    targets=[d.alloc(size*8192) for d in ranks]
    for d,tgt in zip(ranks,targets):
        d.select()
        for i in range(4):
            if i==d.rank:
                continue
            for group,width in (([e.control],256),(e.values,size*8192),(e.parts,size*2048)):
                for ptrs in group:
                    n=ctypes.c_size_t(width)
                    check(d.acl.aclrtMemcpy(address(tgt),n,address(ptrs[i]),n,3))
    print("peer allocation copies ms",(monotonic_ns()-start)/1e6)


def register(ranks,e,size):
    from .resident import freeze,Session
    sessions=[]
    for d in ranks:
        p=Program(d)
        p.exchange=e
        p.ids=d.alloc(4*size)
        p.add("tp4",17,d.rank,*e.control,*e.values[0],*e.parts[0],d.alloc(size*8192))
        freeze(p,size)
        sessions.append(Session(p,1,1,limit=size))
    now=monotonic_ns()
    for s in sessions:
        s.start()
    for s in sessions:
        s.submit(s.prepare(kind=3))
    for s in sessions:
        assert s.collect().action=="exit"
        s.check_links()
    print("AIV registration and exit ms",(monotonic_ns()-now)/1e6)


def test(ranks,init):
    size=128
    e=Exchange(ranks,size)
    outputs=[d.alloc(size*8192) for d in ranks]
    for d in ranks:
        for group,width in ((e.values,4096),(e.parts,1024)):
            for buf in group:
                d.put(torch.zeros((size,width),dtype=torch.bfloat16),buf[d.rank])
    if init:
        init(ranks,e,size)
    for i,(slot,n) in enumerate(((0,21),(1,21),(0,128),(1,128),(0,128))):
        batch=Batch(i,(Request(i,1,0,n,False,True),))
        programs=[]
        for d,dst in zip(ranks,outputs):
            p=Program(d)
            d.put(torch.full((n,4096),d.rank+1.,dtype=torch.bfloat16),e.values[slot][d.rank])
            p.add("tp4",17,d.rank,*e.control,*e.values[slot],*e.parts[slot],dst)
            p.freeze([128])
            p.bind([batch])
            programs.append(p)
        trace=execute(programs)
        e.check(ranks,i+1)
        for d,dst in zip(ranks,outputs):
            compare(i,-1,"sum",torch.full((n,4096),10.,dtype=torch.bfloat16),d.get(dst,(n,4096)))
        print("initialized",bool(init),"slot",slot,n,"us",[t[0]["ticks"]["tp4"]/50 for t in trace])


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--control",action="store_true")
    args=parser.parse_args()
    with devices() as ranks:
        if args.control:
            test(ranks,None)
            test(ranks,copy_links)
        else:
            test(ranks,register)
