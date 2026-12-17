"""Exercise real large buckets with a pruned prompt, including the short last page."""
import argparse
import ctypes
from pathlib import Path

import torch
from safetensors.torch import save_file,load_file

from . import causal, decoded, masked
from .device import mapping
from .mixed_test import batch
from .protocol import Batch,Request
from .resident import specialize
from .runtime import Program,devices,execute
from .snapshot import compare


def create(n, target):
    from .ordered import exp
    rng = torch.Generator().manual_seed(981+n)
    kv = torch.randn(n,512,generator=rng).bfloat16()
    q = torch.randn(n,16,512,generator=rng).bfloat16()
    q[:,0] = 0.
    selected = torch.full((n,2056),-1,dtype=torch.int32)
    for end in range(1,n+1):
        pools,tail = divmod(end,4)
        if pools<=512:
            selected[end-1,:end] = torch.arange(end)
        else:
            ids = torch.randperm(pools,generator=rng)[:512].sort().values
            selected[end-1,:2048] = (4*ids[:,None]+torch.arange(4)).flatten()
            selected[end-1,2048:2048+tail] = torch.arange(pools*4,end)
    y = masked.native(q,kv,selected,exp)
    save_file(dict(q=q,kv=kv,selected=selected,out=y),target)
    print("native",n,flush=True)


def trial(d,n,data,dec):
    m=n+len(dec["q"]) if dec else n
    if dec:
        b = batch(m)
        pg = dec["pages"].clone()
        base = len(dec["kv"])
    else:
        b = Batch(0,(Request(0,1,0,n,False,True),))
        pg = torch.full((1,8192),-1,dtype=torch.int32)
        base = 0
    if not causal.masked_eligible(b):
        raise ValueError("unexpected shape")
    pg[0,:m//128] = base+torch.arange(m//128-1,-1,-1)
    pages = torch.full((m,512),torch.nan,dtype=torch.bfloat16)
    pages[:n]=data["kv"]
    pages=pages.view(-1,128,512).flip(0)
    if dec:
        pages=torch.cat((dec["kv"],pages))
    def inputs(name):
        return torch.cat((dec[name], data[name])) if dec else data[name]
    q,idx,kv,ptr=map(d.put,(inputs("q"),inputs("selected"),pages,pg))
    expected=inputs("out")
    guard=torch.full((m+2,16,512),-49.,dtype=torch.bfloat16)
    dst=d.put(guard)
    buf=dst+16*512*2
    big=d.alloc(64*512*decoded.DEPTH*4)
    small=d.alloc(512*m*4)
    p=Program(d)
    p.add("sparse",21,q,kv,idx,ptr,8192,buf)
    causal.emit(p,"prompt",q,kv,ptr,8192,big,small,buf,selected=idx,limit=8192)
    decoded.emit(p,"decode",q,kv,idx,ptr,8192,small,big,buf)
    for op in p.ops:
        op[28]=1
    p.ops,p.labels=specialize(p,b.graph)
    for op in p.ops:
        op[31]=b.graph
    p.freeze([b.graph])
    p.bind([b])
    if dec:
        addr=int(d.get(p.queue,(1,16),torch.int64)[0,0])
        req=d.get(addr,(33,8),torch.int32)
        req[:,3]=torch.arange(32,-1,-1)
        d.put(req,addr)
    r=execute([p])[0][0]
    guard[1:-1]=expected
    compare(m,3,"whole graph",guard,d.get(dst,guard.shape))
    print(b.mode,m,"prompt",n,"exact including guards","first_us",(r["end"]-r["start"])/50,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    parser.add_argument("--sizes",type=int,nargs="+",choices=(4096,8160,8192),default=(4096,8160))
    args=parser.parse_args()
    paths={n:Path(f"/runs/pruned-{n}.safetensors") for n in args.sizes}
    if args.native:
        import torch_npu
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so"))!=[8]:
            raise RuntimeError("physical 8 required")
        for n,path in paths.items():
            create(n,path)
    else:
        with devices() as (dev,):
            for n,path in paths.items():
                dec=load_file("/runs/mixed-decoded.safetensors") if n==8160 else None
                trial(dev,n,load_file(path),dec)
