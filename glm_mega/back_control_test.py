"""Single-device control isolation using real handoff headers and frozen ACKs."""
from pathlib import Path

import torch

from .back import envelope
from .back_reference import handoff
from .control_test import create
from .g3_inputs import offers,STEPS
from .g6_inputs import IDS,streams
from .inputs import load
from .runtime import devices


def receive(s,path,step,**options):
    b,_,_,ack=handoff(path,step)
    bank=step%2
    slot=s.seq%s.ring
    seq=s.prepare(batch_id=b.batch_id,row_limit=b.n,**options)
    header=s.dev.put(envelope(b,bank))
    s.dev.put(torch.tensor([header,s.acks+slot*4096],dtype=torch.int64),s.commands+128*slot+104)
    s.submit(seq)
    out=s.collect()
    if out.batch!=b or out.status[18]!=bank:
        raise ValueError("ingress descriptor does not match sender")
    state=s.command(kind=2,feedback=ack)
    if state.action!="drained":
        raise ValueError("pending PP1 work after ACK")
    return out,state


def admission(d,root):
    s=create(d,limit=2048,slots=128,pages=130,capacity=258)
    queue=offers(load(root/"inputs.json")[0])
    s.start()
    try:
        for step in STEPS:
            for item in queue[len(s.users):130 if step<3 else 258]:
                s.offer(item.rid,item.tokens,1,item.limit)
            o,state=receive(s,root/"G3",step)
            if step==1 and (o.owners!=tuple(range(64,128)) or s.state()[128:,0].any()):
                raise ValueError("G3 new batch consumed earlier feedback or request 129")
            if step in (2,4) and any(state.status[6:9]):
                raise ValueError("G3 retained pages after drain")
    finally:
        if s.active and s.seq==s.acknowledged:
            assert s.command(kind=3).action=="exit"
    print("G3 two sender groups, admission after ACK, refill",flush=True)


def pressure(d,root):
    s=create(d,limit=2048,slots=4,pages=11,capacity=4)
    path=root/"G6-11"
    for i,t in zip(IDS,streams(root),strict=True):
        s.offer(i,t,max_tokens=2)
    s.start()
    try:
        receive(s,path,0)
        release=s.command(batch_id=1,row_limit=3)
        epoch=release.status[9]
        if release.action!="release" or s.state()[:,0].tolist()!=[4,4,1]:
            raise ValueError("G6 pressure did not retain C")
        held=s.command(kind=2,release_epoch=epoch,confirmed=1)
        if held.action!="release" or held.status[6]!=11:
            raise ValueError("G6 premature reuse")
        receive(s,path,1,release_epoch=epoch,confirmed=2)
        o,_=receive(s,path,2)
        if o.batch.y or s.state()[:,15].tolist()!=[1,1,2]:
            raise ValueError("G6 repeated sample on rebuild")
        _,state=receive(s,path,3)
        if any(state.status[6:9]) or s.state()[:,15].tolist()!=[2,2,2]:
            raise ValueError("G6 unfinished")
    finally:
        if s.active and s.seq==s.acknowledged:
            assert s.command(kind=3).action=="exit"
    print("G6 1+2 pages held until both ACKs, rebuilt once, 6 deliveries",flush=True)


if __name__=="__main__":
    root=Path("/runs/retained82")
    with devices("build/admission/libglm_mega.so") as (d,):
        admission(d,root)
        pressure(d,root)
