"""Compare first access to allocated and mapped boundary banks, same op42."""
from pathlib import Path
import torch
from .back import Receiver, FIELDS, envelope
from .front import Exchange
from .protocol import Feedback, Batch, Request, Boundary
from .resident import Publication, Session,freeze
from .routed import Routed
from .runtime import devices
from .snapshot import read,compare

def main():
    n=128
    _,data,_=read(Path('/runs/retained82/M128/cab1f8b5-checked/pp0-32.safetensors'),
                  include=lambda k:k.startswith("shard."))
    src=[data[f"shard.{r}"] for r in range(4)]
    expected=Boundary.unpack(src)
    with devices('build/back/libglm_mega.so') as ranks:
        # Existing TP startup registers 8192 bytes per row in both value
        # banks. Only bank 1 of the two payloads participates in that scan.
        extent=(len(src[0])+8191)//8192
        e=Exchange(ranks,extent)
        registration=e.registration
        e.registration=lambda d,limit: registration(d,extent)
        cold=[d.alloc(extent*8192,peer=True,zero=True) for d in ranks]
        mapped=e.values[1]
        ss=[]
        for d in ranks:
            p=Routed(d,None,n,1,e)
            p.page_limit=1
            p.page_ptr=d.put(torch.tensor([[-1]*8192],dtype=torch.int32))
            p.ids=d.alloc(n*4)
            p.inputs=[d.alloc(n*w*dt.itemsize) for _,w,dt in FIELDS]
            p.add('restore',42,*p.inputs,*cold,*mapped)
            freeze(p,n)
            ss.append(Receiver(p))
        group=Publication(ss)
        for s in ss: s.start()
        for s in ss:
            assert s.command(kind=2).action=='drained'
            s.check_links()
        for i,bank in enumerate([0,1,0]):
            b=Batch(i,(Request(i,1,0,n,False,True),))
            for s,x,a in zip(ss,src,(cold,mapped)[bank]):
                s.offer(i,torch.arange(n),max_tokens=1)
                s.dev.put(x,a)
            group.submit([s.prepare(batch_id=i,packet=envelope(b,bank)) for s in ss])
            os=[s.collect() for s in ss]
            assert all(o.batch==b for o in os)
            print(('cold','registered','reuse')[i],[(o.trace[3]-o.trace[0])/50000 for o in os],flush=True)
            for s in ss:
                for ptr,(key,w,dt) in zip(s.p.inputs,FIELDS):
                    compare(i,23,key,getattr(expected,key).reshape(n,w),s.dev.get(ptr,(n,w),dt))
            ack=Feedback.from_samples(b,[1])
            group.submit([Session.prepare(s,kind=2,feedback=ack) for s in ss])
            assert all(s.collect().action=='drained' for s in ss)
        group.submit([s.prepare(kind=3) for s in ss])
        assert all(s.collect().action=='exit' for s in ss)
        print('controlled exit',flush=True)

if __name__=='__main__':main()
