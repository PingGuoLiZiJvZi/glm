"""Mapped host slots for four disjoint ACL rank pairs."""
import ctypes as c
import mmap
import os
from contextlib import ExitStack, contextmanager

from .device import check
from .protocol import ROW_BYTES
from .runtime import address

DATA = 128 * 1024
BANK = (DATA + 8192 * (ROW_BYTES // 4) + 65535) & -65536
SPAN = 2 * BANK


class _Ports(tuple):
    """READY, TAKEN, REPLY and DONE persist for the lifetime of the mapping."""
    claimed = False

    def claim(self):
        if self.claimed:
            raise RuntimeError("a new ticket sequence requires fresh boundary mappings")
        self.claimed = True


def _unbind(dev, base):
    dev.select()
    check(dev.acl.aclrtHostUnregister(address(base)))


def _view(stack, dev, fd, *, touch):
    dev.select()
    region = stack.enter_context(mmap.mmap(fd, SPAN, flags=mmap.MAP_SHARED))
    base = c.addressof(c.c_uint8.from_buffer(region))
    if touch:
        c.memset(base, 0, SPAN)
    check(dev.acl.aclrtHostRegisterV2(address(base), c.c_size_t(SPAN), c.c_uint64(2)))
    stack.callback(_unbind, dev, base)
    mapped = c.c_void_p()
    check(dev.acl.aclrtHostGetDevicePointer(address(base), c.byref(mapped), 0))
    if not mapped.value or mapped.value % 32:
        raise RuntimeError("invalid host mapping")
    return mapped.value


@contextmanager
def ports(ranks):
    if tuple(d.physical for d in ranks) != (1,3,5,7,8,9,10,11):
        raise ValueError("unexpected rank mapping")
    with ExitStack() as stack:
        tx, rx = [], []
        for a,b in zip(ranks[:4], ranks[4:], strict=True):
            fd = os.memfd_create(f"glm-boundary-{a.rank}")
            try:
                os.ftruncate(fd, SPAN)
                rx.append(_view(stack, b, fd, touch=True))
                tx.append(_view(stack, a, fd, touch=False))
            finally:
                os.close(fd)
        print("physical pairs", [(a.physical,b.physical) for a,b in zip(ranks[:4],ranks[4:])],
              "registered bytes per pair",SPAN,flush=True)
        # Synchronize before unmapping even after a rejected command.
        for dev in ranks:
            stack.callback(dev.sync)
        yield _Ports((tx,rx))


class Channel:
    """Attach the three device commands to a pair of resident sessions.

    The logical batch sequence never resets. Physical boundary banks and
    queue slots are independent on the two stages. No tokens, graph indices
    or request descriptors pass through the Python controller.
    """
    def __init__(self, front, back, mapped):
        import torch
        mapped.claim()
        self.front, self.back = front, back
        self.ports = mapped
        self.seq = 0
        self.pending = []
        self.buffers = {}
        self.mail = [[s.dev.alloc(4224,peer=True,zero=True) for s in front.sessions]
                     for _ in range(2)]
        self.group = [s.dev.alloc(768,peer=True,zero=True) for s in back.sessions]
        for stage in (front,back):
            for s in stage.sessions:
                if s.active or s.dev.library.glm_queue_words() != 23:
                    raise ValueError("joint queue ABI requires fresh sessions")
                s.dev.put(torch.ones(1,dtype=torch.int64),s.queue+22*8)
                s.joint=True
                self.buffers[s]=(s.dev.alloc(8192,zero=True),s.dev.alloc(256*s.ring,zero=True),
                                 s.dev.alloc(2048*s.ring,zero=True),s.dev.alloc(128*s.ring,zero=True))

    def _prepare(self,stage,mode,batch,options):
        import torch
        bank=batch%2
        incoming=mode==2
        plans=[]
        for s in stage.sessions:
            d=s.dev
            r=d.rank
            slot=s.seq%s.ring
            cmd=s.commands+128*slot
            header,desc,state,clock=self.buffers[s]
            header+=bank*4096
            desc+=slot*256
            base=self.ports[int(incoming)][r]+bank*BANK
            feedback=s.acks+slot*4096 if incoming else self.mail[bank][r]
            plans.append(s.prepare(batch_id=batch,**options))
            if mode==4:
                d.put(torch.tensor([feedback],dtype=torch.int64),cmd+4*8)
            args=[mode,base,batch+1,max(0,batch-1),s.p.shards[bank if incoming else 0],
                  header,feedback,state+slot*2048,500_000_000,r,s.p.shards[1],
                  *self.mail[bank],clock+slot*128,*self.group]
            d.put(torch.tensor(args,dtype=torch.int64),desc)
            d.put(torch.tensor([header if incoming else 0,feedback if incoming else 0,desc],
                               dtype=torch.int64),cmd+13*8)
        return plans

    def _command(self,stage,mode,batch,options):
        stage.publication.submit(self._prepare(stage,mode,batch,options))

    def prepare_decode(self):
        """Populate free command slots. Without tickets neither stage can run."""
        if len(self.pending)!=1 or self.seq>=2**31-1:
            raise BufferError("expected one occupied bank")
        # The other batch is still in flight, so at most 64 owners
        # can be eligible. Only survivors of the ACK will be selected.
        return [(g,g.sessions[0].seq,self._prepare(g,mode,self.seq,dict(row_limit=64)))
                for g,mode in ((self.back,2),(self.front,1))]

    def publish_decode(self,commands):
        if any(g.sessions[0].seq!=seq or plans[0]!=self.seq for g,seq,plans in commands):
            raise BufferError("stale decode commands")
        for g,_,plans in commands:
            g.publication.submit(plans)
        self.pending.append(self.seq)
        self.seq+=1

    def launch(self,*,hold_receiver=False,**options):
        if len(self.pending)>=2 or self.seq>=2**31-1:
            raise BufferError("two boundary banks outstanding or sequence exhausted")
        b=self.seq
        if not hold_receiver:
            self._command(self.back,2,b,options)
        self._command(self.front,1,b,options)
        self.pending.append(b)
        self.seq+=1
        return b

    def release_receiver(self,batch,**options):
        if not self.pending or batch!=self.pending[0]:
            raise BufferError("receiver must take the oldest pending publication")
        self._command(self.back,2,batch,options)

    def acknowledge(self):
        b=self.pending[0]
        self._command(self.front,4,b,dict(kind=2))
        self.pending.pop(0)

    def collect(self,stage,action="run"):
        import torch
        from .protocol import Batch
        outcomes=[s.collect() for s in stage.sessions]
        o=outcomes[0]
        if ((action is not None and o.action!=action) or any((v.action,v.slots,v.owners,v.status[:10])!=
                (o.action,o.slots,o.owners,o.status[:10]) for v in outcomes)):
            raise ValueError(f"rank action/owners differ, expected {action}, got {o.action}")
        if o.action=="run":
            Batch.agree([v.batch for v in outcomes])
            stage.steps+=1
        for s,result in zip(stage.sessions,outcomes,strict=True):
            slot=(s.acknowledged-1)%s.ring
            result.wire=s.dev.get(self.buffers[s][-1]+slot*128,3,torch.int64).tolist()
        return outcomes

    def receive(self,sent):
        import torch
        received=self.collect(self.back)
        b=sent[0].batch
        if any(v.batch!=b or v.status[18]!=b.batch_id%2 for v in received):
            raise ValueError("published and consumed batches differ")
        feedback=[s.feedback(o) for s,o in zip(self.back.sessions,received,strict=True)]
        if any(v!=feedback[0] for v in feedback):
            raise ValueError("PP1 result differs across ranks")
        for s,p in zip(self.back.sessions,self.mail[b.batch_id%2],strict=True):
            slot=(s.acknowledged-1)%s.ring
            a=s.dev.get(s.acks+slot*4096,(len(b.requests),16),torch.int32)
            actual=self.front.ranks[s.dev.rank].get(p,a.shape,torch.int32)
            if not torch.equal(actual,a):
                raise ValueError("returned records differ from PP1")
        return received,feedback[0]

    def step(self,**options):
        self.launch(**options)
        self.acknowledge()
        sent=self.collect(self.front)
        consumed=self.collect(self.front,"drained")
        received,feedback=self.receive(sent)
        return sent,received,consumed,feedback

    def pair(self,**options):
        """Issue two independent batches before either return is committed."""
        if self.pending or self.seq+1>=2**31-1:
            raise BufferError("need two available boundary slots")
        for _ in range(2):
            self.launch(**options)
        for _ in range(2):
            self.acknowledge()
        sent=[self.collect(self.front) for _ in range(2)]
        acks=[self.collect(self.front,kind) for kind in ("blocked","drained")]
        results=[]
        for batch,ack in zip(sent,acks,strict=True):
            post,feedback=self.receive(batch)
            results.append((batch,post,ack,feedback))
        return results

    def admit(self,**options):
        """Under page pressure the sender can request release without publishing."""
        if self.pending or self.seq>=2**31-1:
            raise BufferError("admission requires a drained pipeline")
        batch=self.seq
        while True:
            self._command(self.front,1,batch,options)
            sent=self.collect(self.front,None)
            decision=sent[0]
            if decision.action=="run":
                break
            if decision.action!="release":
                raise BufferError(f"no eligible requests, admission {decision.action}")
            peer=self.back.command(batch_id=batch,**options)[0]
            epoch=decision.status[9]
            if not epoch or (peer.action,peer.status[9])!=("release",epoch):
                raise RuntimeError("stages disagree on release")
            for stage in (self.front,self.back):
                result=stage.command(kind=2,release_epoch=epoch,confirmed=1)[0]
                if result.action!="release" or result.status[9]!=epoch:
                    raise RuntimeError("unexpected page release before peer confirmation")
            options.update(release_epoch=epoch,confirmed=2)
        self.pending.append(batch)
        self.seq+=1
        self.release_receiver(batch,**options)
        self.acknowledge()
        ack=self.collect(self.front,"drained")
        post,feedback=self.receive(sent)
        return sent,post,ack,feedback
