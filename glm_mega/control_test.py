"""Resident control isolation with a small real Cube operation, no model."""
import torch

from .cube import pack
from .protocol import Feedback
from .resident import Session,freeze
from .runtime import devices,Program
from .snapshot import compare


def create(d,limit=8192,slots=128,pages=8192,capacity=256):
    p=Program(d)
    p.ids=d.alloc(limit*4,zero=True)
    w=torch.ones(16,128,dtype=torch.int8)
    x=torch.ones(limit,128,dtype=torch.int8)
    p.out=d.alloc(limit*16*4,zero=True)
    p.add("probe",3,d.put(x),d.put(pack(w)),p.out,128,16,16,128)
    freeze(p,limit)
    return Session(p,slots,pages,capacity=capacity,limit=limit,timeout_ticks=500000000)


def check(s,result,ids):
    b=result.batch
    compare(b.batch_id,"queue","ids",torch.tensor(ids,dtype=torch.int32),s.dev.get(s.p.ids,b.n,torch.int32))
    compare(b.batch_id,"queue","cube",torch.full((b.n,16),128,dtype=torch.int32),
            s.dev.get(s.p.out,(b.n,16),torch.int32))


def smoke(d):
    s=create(d)
    s.start()
    idle=s.command()
    print("empty",idle.action,idle.trace)
    assert idle.action=="idle"
    s.offer(7,[21,22,23],max_tokens=2)
    a=s.command()
    print("first",a.action,a.batch,a.trace)
    check(s,a,[21,22,23])
    b=s.command(feedback=Feedback.from_samples(a.batch,[212]))
    check(s,b,[212])
    assert b.batch.graph==1 and b.batch.requests[0].history==3
    c=s.command(feedback=Feedback.from_samples(b.batch,[213]),kind=2)
    state=s.state()[0,:16]
    print("drain",c.action,state.tolist())
    assert c.action=="drained" and state[2]==4 and state[15]==2 and state[0]==3
    assert s.command(kind=3).action=="exit"


def feedback(o,finish=False):
    return Feedback.from_samples(o.batch,[7000+i for i in range(o.batch.y)],
        [r.request_id for r in o.batch.requests if r.sample] if finish else [])


def graphs(d):
    from .budget import DECODE,PREFILL,cases,budget,example_load
    from time import sleep
    s=create(d,pages=9000,capacity=1024)
    rid=0
    def enqueue(length):
        nonlocal rid
        rid+=1
        s.offer(rid,[rid]*length)
        return rid

    s.start()
    t=s.command(kind=2)
    observed=set()
    def done(o):
        observed.add(o.batch.graph)
        assert s.command(feedback=feedback(o,True),kind=2).action=="drained"
    for n in DECODE+(3,9,17,33,63):
        ids=[enqueue(1) for _ in range(n)]
        a=s.command()
        check(s,a,ids)
        b=s.command(feedback=feedback(a))
        assert b.batch.mode=="decode" and b.batch.n==n
        check(s,b,list(range(7000,7000+n)))
        done(b)
    for n in PREFILL+(65,127,129,8191):
        for _ in range(32):
            enqueue(1)
        a=s.command()
        rest=n-32
        ids=list(range(7000,7032))
        if n==129:
            ids+=[enqueue(17)]*17
            rest-=17
        ids+=[enqueue(rest+1)]*rest
        b=s.command(feedback=feedback(a),row_limit=n)
        check(s,b,ids)
        assert b.batch.y==(33 if n==129 else 32) and b.batch.n==n
        observed.add(b.batch.graph)
        c=s.command(feedback=feedback(b,True))
        check(s,c,ids[-1:])
        done(c)
    assert observed==set(DECODE+PREFILL)
    enqueue(1)
    a=s.command()
    last=s.command(feedback=feedback(a))
    assert last.batch.graph==1
    done(last)
    print("resident graph switches",sorted(observed),"returned",last.batch.graph)
    for _ in range(63):
        enqueue(1)
    a=s.command()
    key=enqueue(16385)
    b=s.command(feedback=feedback(a))
    assert b.batch.requests[-1].length==8129 and b.batch.y==63
    c=s.command(feedback=Feedback.from_samples(b.batch,[8000]*63,[b.batch.requests[0].request_id]))
    assert c.batch.requests[-1].length==8130 and c.batch.y==62
    u=s.command(feedback=feedback(c,True))
    assert u.batch.requests[0].offset==16259 and u.batch.n==126 and u.batch.y==1
    check(s,u,[key]*126)
    done(u)
    for _ in range(32):
        enqueue(1)
    a=s.command()
    enqueue(8193)
    times={int(name[1:]):budget(req,y,example_load,None)[3] for name,req,y in cases() if name.startswith("M")}
    b=s.command(feedback=feedback(a),times=times)
    assert b.batch.n==4096 and b.status[4]==8192
    c=s.command(feedback=feedback(b),row_limit=1024,times=times)
    assert c.batch.n<=1024 and c.batch.n in PREFILL
    u=s.command(feedback=feedback(c,True))
    assert u.batch.n==8193-4064-(c.batch.n-32)
    done(u)
    print("continued 16385",8129,8130,126,"G4",b.batch.n,c.batch.n)
    z=s.command(kind=3)
    print("counter estimate MHz",(z.trace[0]-t.trace[0])*2000/
          (z.issued_ns+z.received_ns-t.issued_ns-t.received_ns))


def flights(d):
    s=create(d)
    for i in range(129):
        s.offer(i,[i])
    s.start()
    a=s.command()
    b=s.command()
    assert len(set(a.slots+b.slots))==128 and b.status[8]==2
    assert s.command().action=="blocked"
    c=s.command(feedback=feedback(a,True))
    assert c.owners==(128,) and c.slots[0] in a.slots
    check(s,c,[128])
    assert s.command(feedback=feedback(b,True),kind=2).action=="blocked"
    assert s.command(feedback=feedback(c,True),kind=3).action=="exit"
    print("in flight 64+64, waiting owner resumed",c.slots)


def pressure(d):
    s=create(d,pages=11)
    for i,length in enumerate((128,256,1024)):
        s.offer(i,[i]*length)
    s.start()
    a=s.command()
    assert a.status[6]==11
    b=s.command(feedback=feedback(a))
    assert b.action=="release" and s.state()[:,0].tolist()==[4,4,1]
    c=s.command(release_epoch=b.status[9],confirmed=1)
    assert c.action=="release" and c.status[6]==11
    e=s.command(release_epoch=b.status[9],confirmed=2)
    assert e.batch.n==257 and e.batch.y==1
    check(s,e,[7002]+[0]*128+[1]*128)
    f=s.command(feedback=feedback(e,True))
    check(s,f,[7000]+[1]*128)
    g=s.command(feedback=feedback(f,True))
    check(s,g,[7001])
    assert s.command(feedback=feedback(g,True),kind=3).action=="exit"
    print("pressure released 1+2, acknowledged twice, prefix reconstruction",e.batch.n,f.batch.n,g.batch.n)


if __name__=="__main__":
    with devices() as (dev,):
        graphs(dev)
        flights(dev)
        pressure(dev)
