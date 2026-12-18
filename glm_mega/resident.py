"""Resident PP0 command and completion rings. Commands never contain a graph."""
from dataclasses import dataclass
from time import monotonic, perf_counter_ns

import torch

from .budget import DECODE, PREFILL, V
from .device import check
from .protocol import Batch, Request, CONTEXT

I=torch.int32
L=torch.int64
ACTIONS=("invalid","run","idle","blocked","release","drained","exit","invalid","snapshot")


def halves(value):
    if not 0<=value<2**64:
        raise ValueError("expected a uint64")
    return [x-2**32 if x>=2**31 else x for x in (value&0xffffffff,value>>32)]


@dataclass
class Outcome:
    action: str
    batch: Batch | None
    slots: tuple
    owners: tuple
    status: list
    trace: list
    issued_ns: int
    received_ns: int


class Session:
    def __init__(self, program, slots, page_limit, *, capacity=256, ring=4, limit=8192,
                 page_table=None, timeout_ticks=3_000_000_000):
        if not 0<slots<=128 or not slots<=capacity or not 0<page_limit<=slots*8192:
            raise ValueError("invalid capacity")
        p=self.p=program
        d=self.dev=program.dev
        self.slots,self.capacity,self.page_limit=slots,capacity,page_limit
        self.ring,self.limit=ring,limit
        self.seq=self.acknowledged=0
        self.submissions={}
        self.users=[]
        self.allocations=[]
        self.active=False
        commands=max([len(p.ops), *(len(v) for v in getattr(p,"graph_labels",{}).values())])
        self.length=(commands+4+15)//16*16
        def mem(size):
            return d.alloc(size,zero=True)
        self.commands=mem(128*ring)
        self.owners=mem(128*capacity)
        self.counter=mem(1024)
        self.free=d.put(torch.arange(page_limit,dtype=I))
        self.pages=page_table or d.put(torch.full((slots,8192),-1,dtype=I))
        self.done=mem(128*ring)
        self.status=mem(128*ring)
        self.trace=mem(8*ring*self.length)
        self.req=mem(2048*ring)
        self.acks=mem(64*64*ring)
        self.curve=mem(128*ring)
        exchange=getattr(p,"exchange",None)
        self.links,self.link_status=exchange.registration(d,limit) if exchange else (0,0)
        self.queue=d.put(torch.tensor([self.commands,ring,self.owners,capacity,
                  self.counter,self.free,self.pages,p.ids,slots,page_limit,self.done,limit,
                  self.status,self.trace,self.req,self.length,timeout_ticks,self.links,0,0,0,0,0],dtype=L))
        self.joint=False

    def offer(self, rid, values, generation=1, max_tokens=64):
        data=torch.as_tensor(values,dtype=I)
        if (len(self.users)>=self.capacity or not 0<len(data)<=CONTEXT or data.ndim!=1 or
                data.min()<0 or data.max()>=V or not 0<max_tokens<=CONTEXT):
            raise ValueError("invalid owner or token stream")
        index=len(self.users)
        capacity=min(CONTEXT,len(data)+max_tokens)
        ptr=self.dev.alloc(4*capacity)
        self.dev.put(data,ptr)
        row=[0,-1,0,len(data),0,max_tokens,0,0,*halves(rid),*halves(generation),*halves(ptr),capacity]
        self.dev.put(torch.tensor(row+[0]*(32-len(row)),dtype=I),self.owners+index*128)
        self.allocations.append((ptr,capacity))
        self.users.append((rid,generation))
        return index

    def start(self):
        if self.active or self.seq:
            raise ValueError("cannot re-launch a session")
        d=self.dev
        d.select()
        check(d.library.launch(d.stream,self.p.plan,self.queue,0))
        self.active=True

    def check_links(self):
        if self.links and self.dev.get(self.link_status,(40,32),I)[:,0].any():
            raise RuntimeError("peer page initialization did not complete")

    def prepare(self, *, feedback=None, kind=1, row_limit=8192, times=None,
                release_epoch=0, confirmed=0, batch_id=None):
        if self.seq-self.acknowledged>=self.ring:
            raise BufferError("command ring full")
        if kind not in (1,2,3) or not 0<=row_limit<=8192:
            raise ValueError("invalid command")
        d=self.dev
        slot=self.seq%self.ring
        n=0
        ack=self.acks+slot*4096
        if feedback is not None:
            records=[]
            for c in feedback.commits:
                index=self.users.index((c.request_id,c.generation))
                records.append([index,feedback.batch_id,c.position,int(c.finished),
                                c.token if c.token is not None else -1,*halves(c.request_id),
                                *halves(c.generation),*([0]*7)])
            if not 1<=len(records)<=64:
                raise ValueError("wrong feedback count")
            d.put(torch.tensor(records,dtype=I),ack)
            n=len(records)
        curve=0
        if times:
            curve=self.curve+slot*128
            ns=[round(times.get(k,0)*1e6) for k in PREFILL]
            if min(ns)<0 or max(ns)>=2**31:
                raise ValueError("invalid duration")
            d.put(torch.tensor(ns,dtype=I),curve)
        batch_id=self.seq if batch_id is None else batch_id
        if not 0<=batch_id<2**31:
            raise ValueError("batch sequence outside this session")
        command=[kind,0,len(self.users),ack,n,row_limit,curve,release_epoch,confirmed,0,0,batch_id]
        if self.joint:
            command.extend([0,0,0])
        address=self.commands+128*slot
        d.put(torch.tensor(command,dtype=L),address+8)
        return batch_id

    def submit(self,batch_id):
        slot=self.seq%self.ring
        self.seq+=1
        tag=torch.tensor([self.seq],dtype=L)
        self.submissions[self.seq]=(batch_id,perf_counter_ns())
        self.dev.put(tag,self.commands+slot*128)

    def _wait_done(self, seq, timeout):
        if not self.acknowledged < seq <= self.seq:
            raise BufferError("no outstanding commands")
        d=self.dev
        slot=(seq-1)%self.ring
        end=monotonic()+timeout
        while True:
            flags=d.get(self.done+slot*128,8,I)
            now=perf_counter_ns()
            if flags[0].item()==seq and flags[7].item()==seq:
                return slot,now
            if monotonic()>=end:
                raise TimeoutError(f"rank {d.rank} waiting for {seq}, saw {flags.tolist()}")

    def pending_owners(self):
        """Read the last ACK without releasing any slots in the ring."""
        slot,_=self._wait_done(self.seq,60)
        header=self.dev.get(self.status+slot*128,8,I).tolist()
        if ACTIONS[header[0]]!="blocked" or not 0<=header[7]<=self.slots:
            raise RuntimeError(f"expected a pending batch after ACK: {header}")
        return header[7]

    def collect(self, timeout=60):
        d=self.dev
        seq=self.acknowledged+1
        slot,now=self._wait_done(seq,timeout)
        self.acknowledged=seq
        batch_id,beg=self.submissions.pop(seq)
        status=d.get(self.status+slot*128,32,I).tolist()
        action=ACTIONS[status[0]]
        if action in ("invalid","exit"):
            d.sync()
            self.active=False
        if action=="invalid":
            raise RuntimeError(f"rank {d.rank} rejected command {seq} {status[:11]}")
        trace=d.get(self.trace+slot*self.length*8,self.length if action=="run" else 4,L).tolist()
        if action=="run":
            graph=(DECODE+PREFILL)[trace[1]]
            trace=trace[:4+len(self.p.graph_labels[graph])]
        if not trace[0] or trace[-1]<trace[0]:
            raise RuntimeError(f"invalid interval {trace[0]} {trace[-1]}")
        batch=None
        owners,slots=[],[]
        if action=="run":
            records=d.get(self.req+slot*2048,(status[1],8),I).tolist()
            req=[]
            for start,count,pos,physical,decode,last,offset,index in records:
                if (start!=sum(r.length for r in req) or not 0<=physical<self.slots or
                        not 0<=index<len(self.users)):
                    raise ValueError("invalid row placement")
                req.append(Request(*self.users[index],pos,count,bool(decode),bool(last),offset))
                owners.append(index)
                slots.append(physical)
            batch=Batch(batch_id,req)
            if (batch.n!=status[2] or batch.n!=trace[2] or len(set(slots))!=len(slots)
                    or batch.y!=status[5] or (DECODE+PREFILL)[trace[1]]!=batch.graph
                    or any(b<a for a,b in zip(trace[3:],trace[4:]))):
                raise ValueError("incorrect graph, rows or intervals")
        return Outcome(action,batch,tuple(slots),tuple(owners),status,trace,beg,now)

    def command(self,**kwargs):
        self.submit(self.prepare(**kwargs))
        return self.collect()

    def transfer(self,spans,*,compare=False):
        """Local replay work between commands. Wait before recycling the list."""
        if not self.joint or not self.active or self.seq!=self.acknowledged:
            raise RuntimeError("snapshot requires a quiescent joint rank")
        if not 0<len(spans)<=256 or any(
                not 0<n<2**32 or n%4 or not a or not b or a%32 or b%32
                for a,b,n in spans):
            raise ValueError("invalid snapshot ranges")
        d=self.dev
        if not hasattr(self,"span_table"):
            self.span_table=d.alloc(256*24)
            self.differences=d.alloc(40*32)
        d.put(torch.tensor(spans,dtype=L),self.span_table)
        command=[5 if compare else 4,self.span_table,len(spans),self.differences]+[0]*11
        d.put(torch.tensor(command,dtype=L),self.commands+128*(self.seq%self.ring)+8)
        self.submit(0)
        o=self.collect()
        if o.action!="snapshot":
            raise ValueError(f"unexpected snapshot outcome {o.action}")
        return not compare or not d.get(self.differences,320,I).any().item()

    def progress(self):
        """Best-effort read of the most recently submitted slot, without acknowledging it."""
        slot=(self.seq-1)%self.ring
        done=self.dev.get(self.done+slot*128,8,I).tolist()
        status=self.dev.get(self.status+slot*128,16,I).tolist()
        trace=self.dev.get(self.trace+slot*self.length*8,self.length,L).tolist()
        result=dict(rank=self.dev.rank,seq=self.seq,ack=self.acknowledged,
                    done=done,status=status,header=trace[:3],current=status[13]==self.seq)
        if getattr(self.p,"exchange",None) is not None:
            addr=self.p.exchange.control[self.dev.rank]
            result["tp_epoch_error"]=self.dev.get(addr,(2,32),I)[:,:2].tolist()
        if (result["current"] and status[0]==1 and trace[0]>0 and status[2]==trace[2] and
                0<=trace[1]<len(DECODE+PREFILL)):
            graph=(DECODE+PREFILL)[trace[1]]
            labels=self.p.graph_labels.get(graph,[])
            # Unwritten entries in this slot belong to a previous round.
            seen=0
            prev=trace[0]
            for tick in trace[3:3+len(labels)]:
                if tick<prev:
                    break
                seen+=1
                prev=tick
            result.update(graph=graph,observed=seen,last=labels[seen-1] if seen else None,
                          next=labels[seen] if seen<len(labels) else "publish")
        return result

    def state(self):
        return self.dev.get(self.owners,(len(self.users),32),I)


class Publication:
    """One TP4 ticket, published only after all local payloads are visible."""
    def __init__(self,sessions):
        first=sessions[0]
        if ([s.dev.rank for s in sessions]!=list(range(4))
                or any(s.seq or s.active or s.ring!=first.ring for s in sessions)):
            raise ValueError("expected four unstarted sessions with equal rings")
        self.sessions=sessions
        # Each AIV polls only local HBM, even while another owner is
        # restoring a large prefix. Only the leader publishes to peers.
        if any(not hasattr(s.dev.library,"glm_queue_words") or s.dev.library.glm_queue_words() not in (22,23)
               for s in sessions):
            raise RuntimeError("TP4 local notification requires a matching resident library")
        self.tickets=[s.dev.alloc(128*s.ring,peer=True,zero=True) for s in sessions]
        self.ptr=self.tickets[0]
        for i,s in enumerate(sessions):
            lines=self.tickets if i==0 else [self.tickets[i],0,0,0]
            s.dev.put(torch.tensor(lines,dtype=L),s.queue+18*8)

    def submit(self,plans):
        s=self.sessions[0]
        seq=s.seq+1
        if (len(plans)!=4 or len(set(plans))!=1 or
                any(v.seq!=s.seq or not v.active or v.seq-v.acknowledged>=s.ring
                    for v in self.sessions)):
            raise ValueError("inconsistent TP4 publication")
        target=self.ptr+(s.seq%s.ring)*128
        tag=torch.tensor([seq],dtype=L)
        issue=perf_counter_ns()
        for v in self.sessions:
            v.seq=seq
            v.submissions[seq]=(plans[0],issue)
        s.dev.put(tag,target)


def specialize(program,capacity):
    """Drop commands only where no batch assigned to this graph can reach them."""
    from .causal import SIZES, LONG
    ops=[]
    labels=[]
    for op,label in zip(program.ops,program.labels,strict=True):
        if op[31]:
            raise ValueError("graph geometry word in use")
        if op[0] in (30,31,32,33) and op[28] and capacity not in SIZES+LONG:
            continue
        if op[0] in (30,31,33) and op[27] and (capacity<=2048 or op[27]>=capacity):
            continue
        # A prefill graph can run both attention segments in the same
        # layer. Keep each QK and its parallel transpose together.
        if op[0] in (34,35,36,37) and op[28] and capacity not in DECODE+SIZES+LONG:
            continue
        if capacity<op[30] and op[0] in (2,29,38):
            continue
        if capacity<op[30] and op[0]==28:
            op=op.copy()
            op[0]=11
            label=label.removesuffix(".post")
        ops.append(op)
        labels.append(label)
    joint_front=getattr(program,"joint_front",False)
    if joint_front and capacity>=128 and ops and ops[0][0]==10:
        ops[0]=ops[0].copy()
        ops[0][5]=1
    pipelined=bool(ops) and (joint_front or ops[0][0]==42)
    if capacity in (1,2,4,8,12)+SIZES+(4096,):
        from .dsa_overlap import overlap_dsa
        ops,labels=overlap_dsa(ops,labels)
    if capacity<=4 and getattr(program,"joint",False):
        from .dsa_overlap import overlap_query
        ops,labels=overlap_query(ops,labels,capacity)
    if capacity<=16:
        from .kda_pair import pair_projections
        ops,labels=pair_projections(ops,labels,stage_state=capacity<=2 and pipelined)
    if capacity<=8:
        from .route_fusion import fuse_route
        ops,labels=fuse_route(ops,labels)
        from .tp_post import bind_short_post
        ops,labels=bind_short_post(ops,labels)
        if 2<=capacity<=4 and getattr(program,"joint",False):
            for op in ops:
                if op[0]==11 and op[19]:
                    op[13]=program.hc_terms
                    op[27:29]=program.hc_columns[op[5]],program.hc_order
        from .router_prefetch import bind_router_prefetch
        ops=bind_router_prefetch(ops)
        if capacity<=4 and getattr(program,"live_combine",False):
            from .live_combine import bind_live_combine
            ops,labels=bind_live_combine(ops,labels)
            if capacity==1 and getattr(program,"joint",False):
                from .live_combine import bind_moe_chain
                ops=bind_moe_chain(ops)
    if capacity>=1024:
        from .projection_tp import stream_projection
        ops,labels=stream_projection(ops,labels)
    if capacity>=128:
        from .mhc_wave import defer_sinkhorn
        ops,labels=defer_sinkhorn(ops,labels)
    if capacity>=1024:
        from .expert_wave import stream_experts
        ops,labels=stream_experts(ops,labels)
    elif capacity==512 and ops[0][0]==42:
        # These PP1 expert projections can reuse each A tile across both
        # column panels without adding a prefix handoff for the short table.
        for i,op in enumerate(ops):
            if op[0]==3 and op[8]:
                if op[4] not in (2048,4096) or op[5:8]!=[4096,4096,op[4]] or any(op[14:16]):
                    raise ValueError("incompatible paired expert projection")
                ops[i]=op.copy()
                ops[i][15]=1
    if capacity>=128:
        from .tp_post import gather_post
        ops,labels=gather_post(ops,labels,capacity,joint_front=joint_front)
    if capacity>=1024:
        from .mhc_stripes import stripes
        ops,labels=stripes(ops,labels,capacity)
    if capacity in LONG:
        from .attention_wave import stream_attention
        ops,labels=stream_attention(ops,labels,capacity,receiver=pipelined)
    if capacity>=24 and pipelined:
        from .attention_wave import group_decode
        ops,labels=group_decode(ops,labels)
    if capacity == 128 and ops and ops[0][0]!=10:
        # Keep the 64-row decode table independent. The 128 table also
        # receives very short prompts, which still need the full vector op.
        for i, op in enumerate(ops):
            if op[0] in (2,28,29,41) and op[30]==128:
                ops[i] = op.copy()
                ops[i][30] = 65
    return ops,labels


def freeze(program, limit=8192):
    """Build separate task tables. The last word carries static graph geometry."""
    tables=[]
    program.graph_labels={}
    for capacity in DECODE+PREFILL:
        if capacity>limit:
            tables.append([0]*4)
            continue
        rows,program.graph_labels[capacity]=specialize(program,capacity)
        ops=torch.tensor(rows,dtype=L)
        ops[:,-1]=capacity
        tables.append([program.dev.put(ops),len(ops),capacity,0])
    program.plan=program.dev.put(torch.tensor(tables,dtype=L))
