"""Check same-graph switching at the KDA projection output threshold."""
from types import SimpleNamespace

import torch

from .front import Front, H, BF
from .protocol import Batch,Request
from .resident import specialize
from .runtime import devices, execute, Program
from .snapshot import compare
from .weights import Weights


def probe(d):
    limit = 2048
    guard = torch.full((limit+1,H), -91., dtype=BF)
    peer = d.alloc(guard.nbytes, peer=True)
    front = Front(d,Weights(),limit,1,exchange=SimpleNamespace(values=[[peer]]))
    front.kda(front.scratch("pre",H))
    proj, copy = front.ops[-2:]
    if proj[0] != 1 or copy[0] != 38 or proj[3] != peer or copy[2] != peer or copy[1] != proj[12]:
        raise ValueError("wrong KDA output descriptors")
    src = torch.randn(limit,2048,generator=torch.Generator().manual_seed(823)).bfloat16()
    d.put(src,proj[1])
    local = d.alloc(guard.nbytes)
    proj[12] = copy[1] = local
    direct = proj.copy()
    direct[3] = d.alloc(guard.nbytes)
    direct[12] = direct[30] = 0
    plan = Program(d)
    plan.ops = [direct,proj,copy]
    plan.labels = ["direct","candidate","copy"]
    for n in (512,1023,1024,1023,2048):
        b = Batch(0, (Request(0,1,0,n,False,True),))
        for dest in (peer,local,direct[3]):
            d.put(guard,dest)
        p = Program(d)
        p.ops,p.labels = specialize(plan,b.graph)
        if len(p.ops) != 2+int(b.graph>=1024):
            raise ValueError("incorrect specialization")
        p.freeze([b.graph])
        p.bind([b])
        execute([p])
        expected = d.get(direct[3],guard.shape)
        if not torch.equal(expected[n:],guard[n:]) or (expected[:n]==guard[:n]).all():
            raise ValueError("invalid direct output")
        compare(n,0,"peer",expected,d.get(peer,guard.shape))
        compare(n,0,"local",expected if n>=1024 else guard,d.get(local,guard.shape))
        print(n,b.graph,"staged" if n>=1024 else "direct","exact, guards intact",flush=True)


if __name__ == "__main__":
    with devices() as (dev,):
        probe(dev)
