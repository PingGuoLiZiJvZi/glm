"""Tiny eight-card rolling feedback test. Run with ./dev.sh --joint python3 tests/vllm_pipeline.py."""
import sys
from pathlib import Path
sys.path[:0]=["serving","."]
from types import SimpleNamespace as NS
from glm_vllm.replica import Replica,inputs
import torch
from glm_mega.back import PART,FIELDS,Receiver,BackStage,BackExchange
from glm_mega.front import Exchange
from glm_mega.runtime import devices
from glm_mega.bridge import ports
from glm_mega.resident import Session,Publication,freeze
from glm_mega.routed import Routed
from glm_mega.stage import Stage

def group(ranks,pages,back):
    cls=BackStage if back else Stage
    g=cls.__new__(cls)
    g.ranks=ranks
    g.steps=g.depth=0
    size=2048
    g.sessions=[]
    e=g.exchange=(BackExchange if back else Exchange)(ranks,size)
    for d in ranks:
        p=Routed(d,None,size,128,e)
        p.ids=d.alloc(size*4)
        p.shards=[v[d.rank] for v in e.shards] if back else []
        fields=[d.alloc(dt.itemsize*w*size,zero=True) for _,w,dt in FIELDS]
        if back:
            p.page_limit=pages
            p.page_ptr=d.put(torch.full((128,8192),-1,dtype=torch.int32))
            logits=torch.full((64,PART),-1.,dtype=torch.bfloat16)
            if d.rank==2: logits[:,17]=9
            p.add("restore",42,*fields,*e.shards[0],*e.shards[1])
            p.add("local_top",45,d.put(logits),d.alloc(64*32),e.top[d.rank],d.rank)
            p.add("feedback",46,d.rank,*e.ready,*e.top)
        else:
            p.publish(fields,double=True)
        freeze(p,size)
        g.sessions.append(Receiver(p,timeout_ticks=500000000) if back else
                   Session(p,128,pages,limit=size,timeout_ticks=500000000))
    g.publication=Publication(g.sessions)
    return g


def plan(count, pos, ending=(), retired=()):
    keys=list(range(count))
    fresh=[NS(req_id=k, prompt_token_ids=[19], num_computed_tokens=0,
              sampling_params=NS(max_tokens=3 if k in ending else 20))
           for k in keys if not pos]
    cached=keys if pos else []
    return NS(num_scheduled_tokens={k:1 for k in keys},
              finished_req_ids=set(retired),preempted_req_ids=set(),
              scheduled_new_reqs=fresh,scheduled_cached_reqs=NS(
                  req_ids=cached,num_computed_tokens=[pos]*len(cached),resumed_req_ids=set()))


def check(replica, count, ending):
    steps=[plan(count,i,ending) for i in range(5)]
    for i,step in enumerate(steps):
        ids,pos=inputs(step)
        work=NS(following=steps[i+1] if i+1<len(steps) else None)
        out=replica.execute(ids,pos,step,work=work)
        assert out=={k:[] if k in ending and i>=3 else [2*PART+17] for k in range(count)}
        split=(count+1)//2
        if i==1:
            assert [n for _,n in replica.last_shape]==[split,count-split]
        if i==1 or (i==2 and not any(k<split for k in ending)):
            assert replica.carried is not None
        if i==2:
            replica.renew_at=0
    assert replica.carried is None and not replica.ch.pending
    replica.execute({}, {}, plan(0,0,retired=range(count)))
    for s,_ in replica.storage:
        assert s.dev.get(s.counter,3,torch.int32).tolist()==[0,0,0]
        assert s.dev.get(s.free,s.page_limit,torch.int32).unique().numel()==s.page_limit
    print("rolling",count,"finished",len(ending),"batch",replica.ch.seq,flush=True)


if __name__=="__main__":
    with devices(Path("build/joint/libglm_mega.so"),joint=True) as ranks,ports(ranks) as mapped:
        a=group(ranks[:4],8192,False)
        z=group(ranks[4:],8192,True)
        r=Replica(a,z,mapped)
        a.start()
        z.start()
        try:
            for count,ending in ((128,()),(80,(70,)),(65,range(33,65)),(64,()),(32,(0,)),(2,(1,))):
                check(r,count,ending)
        finally:
            if not r.ch.pending and not r.carried:
                r.idle()
