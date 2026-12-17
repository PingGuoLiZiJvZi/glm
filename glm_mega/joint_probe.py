"""Resident scheduler, boundary, local top, return and subsequent input, without layers."""
from pathlib import Path
import torch
from .back import PART,FIELDS
from .back_feedback_test import FeedbackProbe,shards
from .bridge import Channel,ports
from .front import Exchange
from .protocol import Boundary
from .resident import Session,Publication,freeze
from .routed import Routed
from .runtime import devices
from .stage import Stage
from .snapshot import compare

class Publisher(Stage):
    def __init__(self,ranks,values):
        self.steps=self.depth=0
        self.ranks=ranks
        e=self.exchange=Exchange(ranks,128)
        self.programs=[]
        self.sessions=[]
        for d in ranks:
            p=Routed(d,None,128,1,e)
            p.ids=d.alloc(512)
            p.error=d.alloc(32,zero=True)
            p.publish([d.put(getattr(values,name)) for name,_,_ in FIELDS],double=True)
            freeze(p,128)
            self.programs.append(p)
            self.sessions.append(Session(p,1,64,limit=128,timeout_ticks=1000000000))
        self.publication=Publication(self.sessions)


def main():
    ref=Boundary.unpack(shards(Path("/runs/retained82"),"D1",1))
    with devices("build/joint/libglm_mega.so",joint=True) as ranks,ports(ranks) as mapped:
        front=Publisher(ranks[:4],ref)
        back=FeedbackProbe(ranks[4:])
        ch=Channel(front,back,mapped)
        for stage in (front,back):
            stage.start()
            for s in stage.sessions:
                s.offer(41,[88],generation=23,max_tokens=2)
        for i,(word,winner) in enumerate(((88,PART*3+4),(PART*3+4,154820))):
            scores=torch.full((4,PART),-6.,dtype=torch.bfloat16)
            scores.view(-1)[winner]=5
            for p,row in zip(back.programs,scores):
                p.dev.put(row,p.logits)
            print("launch",i,flush=True)
            pre,post,ack,feedback=ch.step()
            print("returned",pre[0].batch,feedback,"ticks",pre[0].wire,post[0].wire,ack[0].wire,flush=True)
            if feedback.commits[0].token!=winner:
                raise ValueError("TP4 winner differs")
            for a,b in zip(front.programs,back.programs):
                compare(i,0,"next input",torch.tensor([word],dtype=torch.int32),a.dev.get(a.ids,1,torch.int32))
                for ptr,(name,width,dtype) in zip(b.inputs,FIELDS):
                    compare(i,23,name,getattr(ref,name).reshape(1,width),b.dev.get(ptr,(1,width),dtype))
        for stage in (front,back):
            stage.clear_replay()
            stage.stop()

if __name__=="__main__":
    main()
