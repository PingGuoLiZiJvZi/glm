"""Translate V1 scheduler deltas to the verified two-stage device command ABI."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import logging
from pathlib import Path
from time import monotonic

import torch

from glm_mega.back import BackStage
from glm_mega.bridge import Channel, ports
from glm_mega.protocol import CONTEXT
from glm_mega.resident import halves
from glm_mega.runtime import devices
from glm_mega.stage import Stage
from glm_mega.weights import Weights

VERSION = "02e01cb481654d7f33fb3022e875695ff264b864538c555b96b4bb9c2b819330"
LIB = Path("build/joint/verified/libglm_mega.so")
SLOTS = 128
PAGE = 128
POOL_PAGES = 16384
# A slot's logical page table spans one context, independent of pool size.
PAGES_PER_SLOT = CONTEXT // PAGE
# The A2 runtime limits one kernel task to ~1091 s including queue waits.
# Leave headroom for the longest iteration and the idle polling interval.
RENEW_SECONDS = 900
I = torch.int32
log = logging.getLogger("vllm.glm_mega")


@dataclass
class Owner:
    key: str
    serial: int
    slot: int
    prompt: int
    limit: int
    position: int = 0
    delivered: int = 0
    done: bool = False

    @property
    def pages(self):
        return 0 if self.done else (self.position + PAGE - 1)//PAGE

    def descriptor(self, ptr):
        # Only emit this between fully acknowledged steps. Existing KDA
        # state and page mappings remain indexed by the original device slot.
        # READY with position zero reserves an empty slot on both stages.
        row = [1, self.slot, self.position, self.prompt, 0,
               self.limit, 0, 0, *halves(self.serial), *halves(1), *halves(ptr),
               CONTEXT, self.delivered]
        return row + [0]*(32-len(row))


def inputs(plan):
    fresh = {}
    positions = {}
    for r in plan.scheduled_new_reqs:
        if r.prompt_token_ids is None or r.num_computed_tokens:
            raise ValueError("Expected an uncached text prompt")
        fresh[r.req_id] = r.prompt_token_ids
        positions[r.req_id] = 0
    cached = plan.scheduled_cached_reqs
    for key,pos in zip(cached.req_ids,cached.num_computed_tokens,strict=True):
        positions[key] = pos
        if key in cached.resumed_req_ids:
            if pos:
                raise ValueError("Expected recomputation from the committed prefix")
            fresh[key] = cached.all_token_ids[key]
    return fresh,positions


class Replica:
    def __init__(self, front, back, mapped):
        self.stages = front,back
        self.ch = Channel(front,back,mapped)
        self.serial = 0
        self.limit = {}
        self.live = {}
        self.order = ()
        self.free = list(reversed(range(SLOTS)))
        self.storage = [(s,s.dev.alloc(SLOTS*CONTEXT*4))
                        for stage in self.stages for s in stage.sessions]
        self.last_shape = None
        self.carried = None
        self.rolls = self.overlaps = 0
        self.roll_shape = None
        self.shape_runs = 0
        self.renew_at = monotonic() + RENEW_SECONDS

    def park(self):
        if self.renew_at is None:
            return
        if self.ch.pending or any(s.submissions or s.seq != s.acknowledged
                                  for s,_ in self.storage):
            raise RuntimeError("Cannot renew a kernel with unacknowledged batches")
        # Publish EXIT on both groups before waiting on any ACL stream.
        for stage in self.stages:
            stage.publication.submit([s.prepare(kind=3) for s in stage.sessions])
        for s,_ in self.storage:
            if s.collect().action != "exit":
                raise RuntimeError("Kernel did not finish its last batch")
        self.renew_at = None
        log.info("Parked resident kernels after batch %d",self.ch.seq)

    def ensure_active(self):
        now = monotonic()
        if self.renew_at is not None:
            if now < self.renew_at:
                return
            self.park()
        # EXIT synchronizes all streams. A fresh kernel polls command 1.
        # Only launch-local command rings restart. Keep the live owner table,
        # KV, KDA, TP epochs and monotonic cross-stage batch tickets in HBM.
        for stage in self.stages:
            for s,ticket in zip(stage.sessions,stage.publication.tickets,strict=True):
                empty = torch.zeros(s.ring*128,dtype=torch.uint8)
                for ptr in (s.commands,s.done,ticket):
                    s.dev.put(empty,ptr)
                # Peer buffers were mapped and checked at cold start. They
                # now contain live data, not the initial all-zero test pages.
                s.dev.put(torch.zeros(1,dtype=torch.int64),s.queue+17*8)
                s.seq = s.acknowledged = 0
        for s,_ in self.storage:
            s.start()
        self.renew_at = now + RENEW_SECONDS
        log.info("Relaunched resident kernels after batch %d, retaining %d owners",
                 self.ch.seq,len(self.live))

    def idle(self):
        # Queue timeout: keep the model and request state, stop the idle task.
        self.park()

    def retire(self, keys):
        # Normally EOS and length completion reclaim pages in the device ACK.
        # Stop strings, cancellations and V1 preemption can arrive afterwards.
        # Only these require returning still-live pages, never a model reload.
        retired = []
        for key in keys:
            x = self.live.pop(key,None)
            if x is not None:
                self.free.append(x.slot)
                if x.pages:
                    retired.append(x)
        if retired:
            used = sum(x.pages for x in self.live.values())
            for s,_ in self.storage:
                ids = torch.cat([s.dev.get(s.pages + x.slot*PAGES_PER_SLOT*4, x.pages, I)
                                 for x in retired])
                s.dev.put(ids,s.free+4*used)

    def bind(self, order, tokens):
        if self.ch.pending or any(s.seq!=s.acknowledged for s,_ in self.storage):
            raise RuntimeError("cannot replace an owner in flight")
        # PP1 can finish the first batch before PP0 sees its ACK. Reserve
        # even zero-page owners now so neither stage picks a just-freed slot
        # independently while admitting the second batch.
        held = [x for x in self.live.values() if not x.done]
        if len({x.slot for x in held})!=len(held):
            raise RuntimeError("duplicate live slot")
        # Words 0 and 1 track occupied pages and slots. Tickets, batch IDs,
        # alternating wire banks and TP epochs never restart between requests.
        counter = torch.zeros(256,dtype=I)
        counter[0] = sum(x.pages for x in held)
        counter[1] = len(held)
        counter[6] = sum(not self.live[k].done for k in order)
        if self.ch.seq:
            counter[12],counter[13] = self.ch.seq-1,1
        for x in held:
            counter[32+x.slot] = 1
        selected = [self.live[k] for k in order if not self.live[k].done]
        # All descriptors are READY. Keep continuing prompts before new ones.
        selected.sort(key=lambda x: x.position == 0)
        for s,base in self.storage:
            d = s.dev
            for key,ids in tokens.items():
                d.put(ids,base+self.live[key].slot*CONTEXT*4)
            s.users = [(x.serial,1) for x in selected]
            s.allocations = [(base+x.slot*CONTEXT*4,CONTEXT) for x in selected]
            if selected:
                rows = [x.descriptor(ptr) for x,(ptr,_) in zip(selected,s.allocations,strict=True)]
                d.put(torch.tensor(rows,dtype=I),s.owners)
            d.put(counter,s.counter)
        self.order = order

    def can_roll(self, following, ordered):
        # Only consume a real V1 reservation. Preemption and changing owners
        # require a drained queue before replacing the shared descriptors.
        if (following is None or following.finished_req_ids or following.preempted_req_ids
                or following.scheduled_new_reqs or monotonic() >= self.renew_at
                or tuple(following.num_scheduled_tokens) != self.order
                or len(ordered) != len(self.live)
                or any(n != 1 for n in following.num_scheduled_tokens.values())):
            return False
        cached = following.scheduled_cached_reqs
        if cached.resumed_req_ids or len(cached.req_ids) != len(ordered):
            return False
        return all(self.live[k].position+1 == pos and pos < CONTEXT
                   for k,pos in zip(cached.req_ids,cached.num_computed_tokens,strict=True))

    def launch(self, ordered, sizes, plan, work):
        ch = self.ch
        decode = work is not None and all(
            self.live[k].position >= self.live[k].prompt for k in ordered)
        if self.carried is None:
            # Keep the halves close in duration when owners finish or are
            # preempted. One remaining owner cannot advance until its ACK.
            split = (len(ordered)+1)//2 if decode else 64
            if len(ordered)<=split:
                return (ch.step(row_limit=sum(sizes.values())),)
            # PP0 runs B while PP1 consumes A. ACK A must follow B on PP0.
            for group in (ordered[:split],ordered[split:]):
                ch.launch(row_limit=sum(sizes[k] for k in group))
            ch.acknowledge()
            first = ch.collect(ch.front)
        else:
            reserved,first = self.carried
            self.carried = None
            if reserved is not plan:
                raise RuntimeError("out-of-order V1 pipeline reservation")
            if not ch.pending:
                # All of the preceding B finished. Only A was issued.
                ack = ch.collect(ch.front,"drained")
                post,feedback = ch.receive(first)
                return ((first,post,ack,feedback),)

        # Fill the unused ring slot while the device is still busy. Release
        # only after the ACK and a matching V1 reservation. A discarded
        # preparation has no ticket and is overwritten by the next command.
        leader = ch.front.sessions[0]
        # A carried pair can have fewer survivors than the original split.
        # The published owner count is authoritative until the pair drains.
        front_count = len(first[0].slots)
        prepared = ch.prepare_decode() if decode else None
        owners = leader.pending_owners() if decode else None
        following = work.following if work is not None else None
        # ACK A still counts the in-flight B slots. If A lost an owner,
        # regroup at the next boundary without risking an empty publication.
        roll = (owners == len(ordered)
                and self.can_roll(following,ordered))
        if roll:
            ch.publish_decode(prepared)
        ch.acknowledge()
        # Both runs and both ACKs fit in the four-entry front ring. Validate
        # all ranks while computing the next group, before reusing its mail.
        second = ch.collect(ch.front)
        ack_a = ch.collect(ch.front,"blocked")
        post_a,feedback_a = ch.receive(first)
        if roll:
            # The first group is in flight again. PP0 selects just
            # surviving B owners. PP1 follows the transmitted owner list.
            prepared = ch.prepare_decode()
            remaining = leader.pending_owners()-front_count
            if not 0 <= remaining <= len(ordered)-front_count:
                raise RuntimeError("invalid surviving owner count")
            if remaining:
                ch.publish_decode(prepared)
            ch.acknowledge()
            ahead = ch.collect(ch.front)
            self.carried = following,ahead
        ack_b = ch.collect(ch.front,"blocked" if roll else "drained")
        post_b,feedback_b = ch.receive(second)
        if roll:
            # B's PP1 work and the next PP0 work both fit between B's send
            # and its ACK. Use durations only, without cross-card clock offsets.
            lower = min((a.wire[1]-a.trace[0]) + (z.wire[1]-z.trace[0])
                        - (c.trace[-1]-b.wire[1])
                        for a,z,c,b in zip(ahead,post_b,ack_b,second,strict=True))
            self.rolls += 1
            self.overlaps += int(lower > 0)
            shape = (front_count,len(second[0].slots))
            if shape != self.roll_shape:
                self.roll_shape,self.shape_runs = shape,0
            self.shape_runs += 1
            if self.shape_runs in (1,4,8) or self.rolls % 128 == 0:
                cycle = (ahead[0].trace[0]-first[0].trace[0])/50000
                pp0 = sum(g[0].wire[1]-g[0].trace[0] for g in (first,second))/50000
                pp1 = sum(g[0].wire[1]-g[0].trace[0] for g in (post_a,post_b))/50000
                log.info("Mega pipeline PP1 batch=%d PP0 next=%d overlap_min_ms=%.3f "
                         "confirmed=%d/%d decode=%d cycle_ms=%.3f pp0_ms=%.3f pp1_ms=%.3f "
                         "split=%d+%d",
                         second[0].batch.batch_id,ahead[0].batch.batch_id,
                         max(0,lower)/50000,self.overlaps,self.rolls,len(ordered),cycle,pp0,pp1,
                         *shape)
        return ((first,post_a,ack_a,feedback_a),(second,post_b,ack_b,feedback_b))

    def execute(self, input_ids, positions, plan, *, work=None):
        if self.carried is None:
            self.ensure_active()
        order = tuple(plan.num_scheduled_tokens)
        retired = plan.finished_req_ids | (plan.preempted_req_ids or set())
        self.retire(retired)
        for key in plan.finished_req_ids:
            self.limit.pop(key,None)
        for r in plan.scheduled_new_reqs:
            self.limit[r.req_id] = (r.sampling_params.max_tokens or CONTEXT,len(r.prompt_token_ids))
        tokens = {}
        for key,ids in input_ids.items():
            self.serial += 1
            if key in self.live or not self.free or not 0<len(ids)<CONTEXT:
                raise ValueError("invalid owner admission")
            limit,original = self.limit[key]
            remaining = min(limit-(len(ids)-original),CONTEXT-len(ids))
            if remaining<=0:
                raise ValueError("resumed request already finished")
            self.live[key] = Owner(key,self.serial,self.free.pop(),len(ids),remaining)
            tokens[key] = torch.tensor(ids,dtype=I)
        if order!=self.order or tokens or retired:
            self.bind(order,tokens)
        # V1 may already have reserved a placeholder when PP1 observed EOS.
        # Its result will be dropped by V1. Never execute a reclaimed slot.
        sizes = {k:n for k,n in plan.num_scheduled_tokens.items() if not self.live[k].done}
        if not sizes:
            return {k:[] for k in order}
        if len(order)>SLOTS or sum(sizes.values())>8192:
            raise ValueError("iteration exceeds the resident plan")
        # The device honors decode, active prefill, new prefill priority.
        groups = [[],[],[]]
        serials = {}
        for k in sizes:
            x = self.live[k]
            if x.done or x.position!=positions[k] or not 0<sizes[k]<=max(1,x.prompt-x.position):
                raise RuntimeError("vLLM position diverged from device ACK")
            serials[x.serial] = x
            groups[0 if x.position>=x.prompt else 1 if x.position else 2].append(k)
        ordered = sum(groups,[])
        if any(x.position+sizes[k]<x.prompt for k in ordered[:-1] for x in [self.live[k]]):
            raise RuntimeError("only the last active prompt may be chunked")
        replies = self.launch(ordered,sizes,plan,work)
        samples = {}
        for sent,post,ack,feedback in replies:
            f,z = sent[0],post[0]
            if f.slots!=z.slots:
                raise RuntimeError("different slot mapping across PP groups")
            for r,slot,c in zip(f.batch.requests,f.slots,feedback.commits,strict=True):
                x = serials[c.request_id]
                if (x.key in samples or r.history!=x.position or r.length!=sizes[x.key]
                        or x.slot!=slot or c.position!=r.end):
                    raise RuntimeError("commit does not match scheduled token range")
                x.position = c.position
                x.delivered += int(c.token is not None)
                x.done = c.finished or x.delivered>=x.limit or x.position==CONTEXT
                samples[x.key] = [] if c.token is None else [c.token]
        if samples.keys()!=sizes.keys():
            raise RuntimeError("missing device output")
        shape = [(o[0][0].batch.graph,o[0][0].batch.n) for o in replies]
        if tokens or shape!=self.last_shape:
            log.info("Mega iteration %d decode=%d prefill=%d admitted=%d graph/rows=%s",
                     self.ch.seq,len(groups[0]),len(sizes)-len(groups[0]),len(tokens),shape)
        self.last_shape = shape
        return {k:samples.get(k,[]) for k in order}


@contextmanager
def resident():
    if sha256(LIB.read_bytes()).hexdigest()!=VERSION:
        raise RuntimeError("Expected the verified 02e01cb4 library")
    weights = Weights()
    with devices(LIB,joint=True) as ranks,ports(ranks) as mapped,ThreadPoolExecutor(2) as workers:
        left = workers.submit(Stage,ranks[:4],weights,None,pages=POOL_PAGES,joint=True)
        back = BackStage(ranks[4:],weights,pages=POOL_PAGES,joint=True)
        replica = Replica(left.result(),back,mapped)
        try:
            list(workers.map(lambda s:s.start(),replica.stages))
            log.info("Mega resident %s ready on PP0 1,3,5,7 and PP1 8,9,10,11 with %d usable KV pages",
                     VERSION,POOL_PAGES)
            yield replica
        finally:
            for stage in replica.stages:
                if all(s.active and s.seq==s.acknowledged for s in stage.sessions):
                    stage.stop()
