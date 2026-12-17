"""PP1 receives four boundary shards, commits its state and publishes feedback."""
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import monotonic

import torch

from .cube import pack
from .front import BF, FP, H, Exchange
from .kda_blocks import bind_chunks
from .protocol import Boundary, Commit, Feedback, ROW_BYTES
from .resident import Session, Publication, halves, freeze
from .stage import Paged, Stage
from .weights import NORM, HEAD

PART = 154880//4
FIELDS = (("hidden", H, BF), ("residual",4*H,BF), ("post",4,FP), ("comb",16,FP))


class BackExchange(Exchange):
    def __init__(self,ranks,size):
        if len(ranks)!=4 or not 1<=size<=8192:
            raise ValueError("invalid PP1 exchange geometry")
        self.control=[d.alloc(256,peer=True,zero=True) for d in ranks]
        # Both payload banks and the two TP workspaces use peer memory.
        # Check their pages together at entry startup. The existing link
        # probe visits four spans of 8192,8192,2048,2048 bytes per unit.
        shard=(size*(ROW_BYTES//4)+511)//512*512
        self.span=2*H*size
        required=2*(shard+self.span+self.span//4)+64*32+256
        self.units=(required+20479)//20480
        self.bases=[d.alloc(self.units*20480,peer=True,zero=True) for d in ranks]
        self.values=[self.at(0),self.at(self.span)]
        self.parts=[self.at(2*self.span),self.at(2*self.span+self.span//4)]
        first=2*(self.span+self.span//4)
        self.shards=[self.at(first),self.at(first+shard)]
        self.top=self.at(first+2*shard)
        self.ready=self.at(first+2*shard+64*32)

    def at(self,offset):
        return [base+offset for base in self.bases]

    def registration(self,dev,size):
        if self.span!=size*2*H:
            raise ValueError("PP1 graph limit changed after allocation")
        offsets=(0,8192,16384,18432)
        spans=[ptr for offset in offsets for ptr in self.at(offset*self.units)]
        check=dev.put(torch.full((40,32),-1,dtype=torch.int32))
        return dev.put(torch.tensor([dev.rank,*self.control,*spans,self.units,check],
                                    dtype=torch.int64)),check


def envelope(batch,bank):
    if batch.row_map!=tuple(range(batch.n)) or bank not in (0,1):
        raise ValueError("expected the PP0 request-ordered publication")
    words=[batch.batch_id,len(batch.requests),batch.n,batch.y,bank,0,0,0]
    start=0
    for r in batch.requests:
        words.extend([*halves(r.request_id),*halves(r.generation),start,r.length,r.history,
                      r.decode,r.last,r.offset,0,0])
        start+=r.length
    return torch.tensor(words,dtype=torch.int32)


class Receiver(Session):
    def __init__(self,p,**kw):
        super().__init__(p,p.slots,p.page_limit,page_table=p.page_ptr,limit=p.size,**kw)
        self.input_headers=[self.dev.alloc(4096) for _ in range(self.ring)]

    def prepare(self,*,packet=None,**kw):
        if kw.get("feedback") is not None:
            raise ValueError("PP1 commits its own feedback")
        batch_id=super().prepare(**kw)
        slot=self.seq%self.ring
        header=0
        if packet is not None:
            if packet[0].item()!=batch_id or packet[2].item()>self.limit:
                raise ValueError("wrong boundary publication")
            header=self.dev.put(packet,self.input_headers[slot])
        self.dev.put(torch.tensor([header,self.acks+4096*slot],dtype=torch.int64),
                     self.commands+128*slot+13*8)
        return batch_id

    def feedback(self,o):
        b=o.batch
        if o.status[15:18]!=[len(b.requests),b.y,b.batch_id] or o.status[8]:
            raise ValueError("incomplete PP1 publication")
        ptr=self.acks+((self.acknowledged-1)%self.ring)*4096
        records=self.dev.get(ptr,(len(b.requests),16),torch.int32).tolist()
        result=[]
        for row,owner,r in zip(records,o.owners,b.requests,strict=True):
            if (row[:3]!=[owner,b.batch_id,r.end] or row[3] not in (0,1)
                    or row[5:9]!=halves(r.request_id)+halves(r.generation)
                    or (not r.sample and row[4]!=-1)):
                raise ValueError("incorrect PP1 feedback ownership")
            result.append(Commit(r.request_id,r.generation,row[2],bool(row[3]),
                                 row[4] if r.sample else None))
        ack=Feedback(b.batch_id,tuple(result))
        ack.validate(b)
        return ack


class PP1(Paged):
    live_combine=True

    def __init__(self,d,w,size,slots,exchange,pages,*,stop=45,offers=256,joint=False):
        super().__init__(d,w,size,slots,exchange,pages)
        if stop not in (28,45):
            raise ValueError("expected the four-layer isolation or complete PP1")
        self.joint=joint
        self.layers_range=range(24,stop)
        self.shards=tuple(v[self.r] for v in exchange.shards)
        self.peer_allocation=exchange.bases[self.r]
        self.ids=d.alloc(4*size)
        self.error=d.alloc(32,zero=True)
        self.inputs=tuple(self.scratch("input."+name,width,dtype) for name,width,dtype in FIELDS)
        self.add("23.restore",42,*self.inputs,*exchange.shards[0],*exchange.shards[1])
        output=self.transform(self.inputs,self.layers_range,None,True)
        bind_chunks(self, prefetch=True)
        self.tail(w,output)
        freeze(self,size)
        self.session=Receiver(self,capacity=offers,timeout_ticks=3_000_000_000)

    def tail(self,w,output):
        e=self.exchange
        rows=self.scratch("sample",H,rows=64)
        self.hidden=self.scratch("hidden",H)
        self.add("44.norm",43,*output,rows,0,0,self.dev.put(w[NORM]),self.hidden,output[1])
        weight=self.dev.put(pack(w.get(HEAD,self.r,runtime=True)))
        self.logits=self.scratch("vocab",PART,rows=64)
        self.add("44.lm_head",44,rows,weight,self.logits,H,PART,PART,H)
        partial=self.scratch("candidates",8,FP,rows=64)
        self.add("44.local_top",45,self.logits,partial,e.top[self.r],self.r)
        self.add("44.feedback",46,self.r,*e.ready,*e.top,1)


class BackStage(Stage):
    """Group submission uses the same clocks and one common ticket as PP0."""
    def __init__(self,ranks,w,*,size=8192,slots=128,pages=8192,stop=45,offers=258,joint=False):
        self.ranks=ranks
        self.steps=0
        self.depth=stop-24
        self.version=sha256(Path(ranks[0].library._name).read_bytes()).hexdigest()
        start=monotonic()
        self.exchange=BackExchange(ranks,size)
        def build(d):
            return PP1(d,w,size,slots,self.exchange,pages,stop=stop,offers=offers,joint=joint)
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.programs=list(pool.map(build,ranks))
        self.sessions=[p.session for p in self.programs]
        self.publication=Publication(self.sessions)
        for p,ticket in zip(self.programs,self.publication.tickets,strict=True):
            p.ticket=ticket
        self.load=monotonic()-start
        self.memory=[p.memory_report() for p in self.programs]
        self.reports=[]
        print("PP1",self.version[:8],"load_s",round(self.load,3),
              "available MiB",[v["free"]//2**20 for v in self.memory],flush=True)

    def receive(self,batch,shards,*,times=None,row_limit=None,release_epoch=0,confirmed=0):
        b=replace(batch,batch_id=self.steps)
        bank=self.steps%2
        Boundary.check_parts(shards,b.n)
        packet=envelope(b,bank)
        for p,shard in zip(self.programs,shards,strict=True):
            p.dev.put(shard,p.shards[bank])
        outcomes=self.command(packet=packet,batch_id=b.batch_id,
                              row_limit=b.n if row_limit is None else row_limit,times=times,
                              release_epoch=release_epoch,confirmed=confirmed)
        if any(o.action!="run" for o in outcomes):
            raise ValueError(f"PP1 rejected the incoming batch with {outcomes[0].action}")
        if any(o.batch!=b or o.status[18]!=bank for o in outcomes):
            raise ValueError("PP1 ingress descriptor differs from PP0")
        acks=[s.feedback(o) for s,o in zip(self.sessions,outcomes,strict=True)]
        if any(a!=acks[0] for a in acks):
            raise ValueError("inconsistent TP4 feedback")
        for d,ptr in zip(self.ranks,self.exchange.ready):
            ready=d.get(ptr,2,torch.int32).tolist()
            if ready[1]:
                raise RuntimeError("PP1 local winner synchronization failed")
        return outcomes,acks[0]
