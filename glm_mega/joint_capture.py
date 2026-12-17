"""Test-only state snapshots and bitwise comparison on the resident ranks."""
from copy import copy
from math import prod

import torch

from .back import FIELDS,PART
from .protocol import CONTEXT,ROW_BYTES
from .verify_front import _pages


class Capture:
    """A per-rank arena for deferred G3 reads and repeated samples.

    Copy the exact physical layouts. The ordinary verifier later gathers
    logical rows from the saved page table exactly as on the live stage.
    """
    def __init__(self,dev,size):
        self.dev=dev
        self.size=size
        self.base=dev.alloc(size)
        self.used=0
        self.spans=[]
        self.reference=None

    def take(self,ptr,nbytes):
        end=self.used+nbytes
        if not nbytes or end>self.size:
            raise BufferError(f"capture requires {end} of {self.size} bytes")
        out=self.base+self.used
        self.spans.append((out,ptr,nbytes))
        self.used=(end+511)&-512
        return out

    def flush(self,s,compare=False):
        spans=self.spans
        self.spans=[]
        return s.transfer(spans,compare=compare)

    def preserve(self,program,outcome,front):
        p=copy(program)
        b=outcome.batch
        n=b.n
        if front:
            p.ids=self.take(p.ids,n*4)
            k=outcome.status[11]
            p.shards=list(p.shards)
            p.shards[k]=self.take(p.shards[k],n*(ROW_BYTES//4))
        else:
            p.inputs=[self.take(ptr,n*width*dtype.itemsize)
                      for ptr,(_,width,dtype) in zip(p.inputs,FIELDS,strict=True)]
            p.hidden=self.take(p.hidden,n*4096*2)
            if b.y:
                p.logits=self.take(p.logits,b.y*PART*2)
        p.audit={key:self.take(ptr,n*(2056 if key[1]=="selected" else 8)*4)
                 for key,ptr in p.audit.items()}
        slots=outcome.slots
        count=max(slots)+1
        table=p.dev.get(p.page_ptr,(p.slots,8192),torch.int32)
        ids=_pages(p,table,b,slots)
        pages=1+max(max(row) for row in ids)
        if pages>p.page_limit:
            raise ValueError("page outside the live pool")
        p.page_ptr=self.take(p.page_ptr,table.nbytes)
        p.pages_by_layer={l:(self.take(kv,pages*128*1024),self.take(pool,pages*32*256),
                                self.take(tail,count*3072))
                          for l,(kv,pool,tail) in p.pages_by_layer.items()}
        p.state={name:(self.take(ptr,count*prod(shape[1:])*dtype.itemsize),shape,dtype)
                 for name,(ptr,shape,dtype) in p.state.items()}
        return p


class LongComparison(Capture):
    """Segment a 1M state across the audit arena and idle decode backup.

    No address returned by preserve() escapes this comparison. Large fields
    can straddle allocations. Only the physical copy/compare spans are used.
    """
    def __init__(self,arena,bank):
        self.spans=[]
        self.free=arena.size
        self.cursor=arena.base
        self.segments=bank.lend()

    def take(self,ptr,nbytes):
        start=ptr
        while nbytes:
            if not self.free:
                self.cursor,self.free=next(self.segments)
            n=min(nbytes,self.free)
            self.spans.append((self.cursor,ptr,n))
            consumed=(n+511)&-512
            self.cursor+=consumed
            self.free-=consumed
            ptr+=n
            nbytes-=n
        return start


def allocate(stage,size=4352<<20):
    return list(stage.workers.map(lambda dev:Capture(dev,size),stage.ranks))


def snapshot(stage,outcomes,buffers,front):
    """The next front command may overwrite transient rows immediately."""
    saved=copy(stage)
    def freeze(p,o,b):
        frozen=b.preserve(p,o,front)
        b.flush(p.session)
        return frozen
    saved.programs=list(stage.workers.map(freeze,stage.programs,outcomes,buffers))
    return saved


def committed(saved,buffers):
    """Freeze owner positions after ACK, before any further release.

    Committed token positions are append-only through the end of the group.
    No owner is replaced and allocations remain live until all checks finish.
    """
    def freeze(s,buf):
        out=copy(s)
        out.owners=buf.take(s.owners,len(s.users)*128)
        buf.flush(s)
        return out
    saved.sessions=list(saved.workers.map(freeze,saved.sessions,buffers))

def repeat(stage,outcomes,buffers,front,*,prime):
    """Compare the entire previous layout only for repeated, identical cases.

    The first batch must already have passed independent host verification.
    Any changed layout or bit falls back to a full, detailed host comparison.
    The owner records and feedback are always checked on the host.
    """
    def rank(p,o,buf):
        buf.used=0
        store=buf
        if len(o.batch.requests)==1 and o.batch.requests[0].history==CONTEXT-2:
            if tuple(o.slots)!=(0,) or p.dev.get(p.page_ptr,8192,torch.int32).tolist()!=list(range(8192)):
                raise ValueError("terminal replay requires a contiguous, verified prefix in slot zero")
            store=LongComparison(buf,p.decode_bank)
        store.preserve(p,o,front)
        # Queue/boundary rotation may change source addresses independently
        # of the output geometry. The saved addresses and lengths are fixed.
        layout=(o.slots,o.owners,[(saved,n) for saved,src,n in store.spans])
        if prime:
            store.flush(p.session)
            buf.reference=layout
            return True
        if buf.reference is None:
            raise ValueError("no verified state in this arena")
        equal=store.flush(p.session,compare=True)
        return equal and layout==buf.reference
    return all(list(stage.workers.map(rank,stage.programs,outcomes,buffers)))
