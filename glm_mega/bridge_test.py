"""G7 transport isolation using actual frozen boundary bytes and return IDs."""
from dataclasses import replace
import json
from pathlib import Path

import torch

from .back import envelope
from .back_reference import front_source
from .bridge import BANK, ports
from .resident import halves
from .runtime import Program, devices
from .snapshot import read, compare

ROOT=Path("/runs/retained82")
LIB="build/joint/libglm_mega.so"
REPORT=Path("build/baseline-7d585639-flow/pp1-7d585639-flow.json")
I,L=torch.int32,torch.int64
SEND, RECEIVE, PUSH, PULL = range(1,5)


def sample(log, case, ticket):
    row=next(x for x in log if x["scenario"]==case)
    file=front_source(ROOT/case)/Path(row["reference"]).name.replace("back-","pp0-")
    batch,parts,_=read(file,include=lambda k:k.startswith("shard."))
    batch=replace(batch,batch_id=ticket-1)
    header=envelope(batch,(ticket-1)%2)
    ack=torch.zeros(len(batch.requests),16,dtype=I)
    for i,c in enumerate(row["feedback"]):
        ack[i,:9]=torch.tensor([i,ticket-1,c["position"],int(c["finished"]),c["token"],
                               *halves(c["request_id"]),*halves(c["generation"])],dtype=I)
    return batch,header,ack,[parts[f"shard.{i}"] for i in range(4)]


class Endpoint:
    def __init__(self,d,base):
        self.d,self.base=d,base
        self.data=d.alloc(84049920)
        self.header=d.alloc(4096,zero=True)
        self.ack=d.alloc(4096,zero=True)
        self.status=d.alloc(2048,zero=True)
        self.desc=d.alloc(256)

    def prepare(self,mode,packet,*,reject=False):
        b,header,ack,parts=packet
        ticket=b.batch_id+1
        d=self.d
        if mode==SEND:
            d.put(header,self.header)
            d.put(parts[d.rank],self.data)
        if mode==PUSH:
            d.put(ack,self.ack)
        desc=[mode,self.base+(b.batch_id%2)*BANK,ticket,max(0,ticket-2),
              self.data,self.header,self.ack,self.status,50000 if reject else 50000000,d.rank]
        d.put(torch.tensor(desc,dtype=L),self.desc)
        self.p=Program(d)
        self.p.add("wire",49,self.desc,len(b.requests))
        self.p.freeze([b.graph])
        self.p.bind([b])

    def finish(self,mode,packet,*,reject=False):
        b,header,ack,parts=packet
        d=self.d
        d.sync()
        code=d.get(self.status+40*32,1,I).item()
        expected=-1 if reject else b.n if mode<=RECEIVE else len(b.requests)
        if code!=expected:
            raise ValueError(f"card {d.physical} mode {mode} ticket {b.batch_id+1}: {code} != {expected}")
        if mode==RECEIVE:
            compare(b.batch_id,23,"header",header,d.get(self.header,header.shape,I))
            part=parts[d.rank]
            compare(b.batch_id,23,"payload",part,d.get(self.data,part.shape,part.dtype))
        elif mode==PULL:
            compare(b.batch_id,44,"feedback",ack,d.get(self.ack,ack.shape,I))
        report,=self.p.report()
        return report["end"]-report["start"]


def run(packet,*groups,reject=False):
    active=[(mode,e) for mode,ends in groups for e in ends]
    for mode,e in active:
        e.prepare(mode,packet,reject=reject)
    for _,e in active:
        e.p.launch()
    ticks=[e.finish(mode,packet,reject=reject) for mode,e in active]
    print("ticket",packet[0].batch_id+1,"rows",packet[0].n,"directions",
          [m for m,_ in groups],"blocked" if reject else "complete","ticks",ticks,flush=True)


def main():
    rows=json.loads(REPORT.read_bytes())["reports"]
    a,b,c=[sample(rows,k,i) for i,k in enumerate(("D1","P8192","P4096"),1)]
    with devices(LIB,joint=True) as ranks, ports(ranks) as (tx,rx):
        front=[Endpoint(d,p) for d,p in zip(ranks[:4],tx,strict=True)]
        back=[Endpoint(d,p) for d,p in zip(ranks[4:],rx,strict=True)]
        def respond(packet):
            run(packet,(PULL,front[:1]),(PUSH,back[:1]))
        run(a,(SEND,front))
        run(b,(RECEIVE,back),(SEND,front))
        run(c,(SEND,front),reject=True)
        run(a,(RECEIVE,back))
        respond(b)
        respond(a)
        run(c,(RECEIVE,back),(SEND,front))
        respond(c)
    print("G7 all bytes checked, two banks released")


if __name__=="__main__":
    main()
