"""Exercise the PP1 wire and winner reduction without loading model weights."""
from pathlib import Path

import torch

from .back import BackExchange, BackStage, Receiver, FIELDS, PART
from .back_control import reject_overflow
from .protocol import Batch, Request, Boundary, Feedback
from .reference import EOS
from .resident import Publication, freeze
from .routed import Routed
from .runtime import devices
from .snapshot import compare, read


class FeedbackProbe(BackStage):
    def __init__(self,ranks):
        self.steps=self.depth=0
        self.ranks=ranks
        size=8192
        e=self.exchange=BackExchange(ranks,size)
        self.sessions=[]
        self.programs=[]
        for d in ranks:
            p=Routed(d,None,size,1,e)
            p.page_limit=64
            p.page_ptr=d.put(torch.full((1,8192),-1,dtype=torch.int32))
            p.ids=d.alloc(size*4)
            p.error=d.alloc(32,zero=True)
            p.shards=[v[d.rank] for v in e.shards]
            p.inputs=[d.alloc(size*w*dt.itemsize) for _,w,dt in FIELDS]
            p.logits=d.alloc(PART*2)
            p.add("restore",42,*p.inputs,*e.shards[0],*e.shards[1])
            p.add("local_top",45,p.logits,d.alloc(64*32),e.top[d.rank],d.rank)
            p.add("feedback",46,d.rank,*e.ready,*e.top)
            freeze(p,size)
            self.programs.append(p)
            self.sessions.append(Receiver(p))
        self.publication=Publication(self.sessions)


def shards(root,case,step):
    file=root/case/"cab1f8b5-checked"/f"pp0-{step}.safetensors"
    _,data,_=read(file,include=lambda k:k.startswith("shard."))
    return [data[f"shard.{r}"] for r in range(4)]


def main():
    root=Path("/runs/retained82")
    payloads={n:shards(root,case,k) for n,case,k in
              ((1,"D1",1),(4096,"P4096",0),(8192,"P8192",0))}
    with devices("build/admission/libglm_mega.so") as ranks:
        stage=FeedbackProbe(ranks)
        stage.start()
        try:
            for i,(n,top) in enumerate(zip((1,4096,8192,1),(*EOS,7),strict=True)):
                # Same logical ID, one physical slot, monotonically new generation.
                batch=Batch(i,(Request(101,i+1,0,n,False,True),))
                scores=torch.full((PART*4,),-3.,dtype=torch.bfloat16)
                scores[top]=8.
                if top==7:
                    scores[[9,4097,PART+3,EOS[0]]]=8.
                for p,s,values in zip(stage.programs,stage.sessions,scores.chunk(4),strict=True):
                    s.offer(101,torch.arange(n),i+1,2 if top in EOS else 1)
                    p.dev.put(values,p.logits)
                result,ack=stage.receive(batch,payloads[n])
                if ack!=Feedback.from_samples(batch,[top],[101] if top in EOS else []):
                    raise ValueError("wrong EOS or global tie result")
                boundary=Boundary.unpack(payloads[n])
                for p,s,o in zip(stage.programs,stage.sessions,result,strict=True):
                    if (o.status[18]!=(i&1) or o.slots!=(0,) or o.owners!=(i,) or
                            any(o.status[6:9]) or s.state()[:,15].tolist()!=[1]*(i+1)):
                        raise ValueError("bank or owner reuse failed")
                    for ptr,(name,width,dtype) in zip(p.inputs,FIELDS,strict=True):
                        compare(i,23,name,getattr(boundary,name).reshape(n,width),p.dev.get(ptr,(n,width),dtype))
            stage.clear_replay()
            print("EOS",EOS,"tie 7, slots 0, banks 0/1/0/1, exact shards 1/4096/8192/1",flush=True)
            print("host and device rejected",reject_overflow(stage),flush=True)
        finally:
            if all(s.active and s.seq==s.acknowledged for s in stage.sessions):
                stage.stop()


if __name__=="__main__":
    main()
