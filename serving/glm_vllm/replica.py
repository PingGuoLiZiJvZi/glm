"""Translate V1 scheduler deltas to the verified two-stage device command ABI."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
import logging
from pathlib import Path

import torch

from glm_mega.back import BackStage
from glm_mega.bridge import Channel, ports
from glm_mega.protocol import CONTEXT
from glm_mega.resident import halves
from glm_mega.runtime import devices
from glm_mega.stage import Stage
from glm_mega.weights import Weights

VERSION = "9d00febaab460669e55ef7d83c98bb949431b7f6a010205ddd95a664ed5877cd"
LIB = Path("build/joint/verified/libglm_mega.so")
SLOTS = 128
PAGES = 8192
PAGE = 128
I = torch.int32
log = logging.getLogger("vllm.glm_mega")


@dataclass
class Owner:
    key: str
    serial: int
    arena: int
    prompt: int
    limit: int
    position: int = 0
    slot: int = -1
    delivered: int = 0
    done: bool = False

    @property
    def pages(self):
        return 0 if self.done else (self.position + PAGE - 1)//PAGE

    def descriptor(self, ptr):
        # Only emit this between fully acknowledged steps. Existing KDA
        # state and page mappings remain indexed by the original device slot.
        row = [int(self.slot >= 0), self.slot, self.position, self.prompt, 0,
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

    def idle(self):
        for stage in self.stages:
            if stage.command(kind=2)[0].action != "drained":
                raise RuntimeError("unexpected device work")

    def retire(self, keys):
        # Normally EOS and length completion reclaim pages in the device ACK.
        # Stop strings, cancellations and V1 preemption can arrive afterwards.
        # Only these require returning still-live pages, never a model reload.
        retired = []
        for key in keys:
            x = self.live.pop(key,None)
            if x is not None:
                self.free.append(x.arena)
                if x.pages:
                    retired.append(x)
        if retired:
            used = sum(x.pages for x in self.live.values())
            for s,_ in self.storage:
                ids = torch.cat([s.dev.get(s.pages + x.slot*PAGES*4, x.pages, I) for x in retired])
                s.dev.put(ids,s.free+4*used)

    def bind(self, order, tokens):
        if self.ch.pending or any(s.seq!=s.acknowledged for s,_ in self.storage):
            raise RuntimeError("cannot replace an owner in flight")
        held = [x for x in self.live.values() if x.pages]
        if len({x.slot for x in held})!=len(held):
            raise RuntimeError("duplicate live slot")
        # Words 0 and 1 track occupied pages and slots. Tickets, batch IDs,
        # alternating wire banks and TP epochs never restart between requests.
        counter = torch.zeros(256,dtype=I)
        counter[0] = sum(x.pages for x in held)
        counter[1] = len(held)
        counter[6] = len(order)
        if self.ch.seq:
            counter[12],counter[13] = self.ch.seq-1,1
        for x in held:
            counter[32+x.slot] = 1
        selected = [self.live[k] for k in order]
        for s,base in self.storage:
            d = s.dev
            for key,ids in tokens.items():
                d.put(ids,base+self.live[key].arena*CONTEXT*4)
            s.users = [(x.serial,1) for x in selected]
            s.allocations = [(base+x.arena*CONTEXT*4,CONTEXT) for x in selected]
            if selected:
                rows = [x.descriptor(ptr) for x,(ptr,_) in zip(selected,s.allocations,strict=True)]
                d.put(torch.tensor(rows,dtype=I),s.owners)
            d.put(counter,s.counter)
        self.order = order

    def launch(self, ordered, sizes):
        # vLLM budgets the entire iteration. The second device batch can
        # have a shorter final prompt chunk. It must not spend the first
        # batch's budget again.
        if len(ordered)<=64:
            return (self.ch.step(row_limit=sum(sizes.values())),)
        ch = self.ch
        for group in (ordered[:64],ordered[64:]):
            ch.launch(row_limit=sum(sizes[k] for k in group))
        ch.acknowledge()
        ch.acknowledge()
        sent = [ch.collect(ch.front) for _ in range(2)]
        ack = [ch.collect(ch.front,kind) for kind in ("blocked","drained")]
        result = []
        for pre,committed in zip(sent,ack,strict=True):
            post,reply = ch.receive(pre)
            result.append((pre,post,committed,reply))
        return result

    def execute(self, input_ids, positions, plan):
        sizes = plan.num_scheduled_tokens
        order = tuple(sizes)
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
        if not order:
            return {}
        if len(order)>SLOTS or sum(sizes.values())>8192:
            raise ValueError("iteration exceeds the resident plan")
        # The device honors decode, active prefill, new prefill priority.
        groups = [[],[],[]]
        serials = {}
        for k in order:
            x = self.live[k]
            if x.done or x.position!=positions[k] or not 0<sizes[k]<=max(1,x.prompt-x.position):
                raise RuntimeError("vLLM position diverged from device ACK")
            serials[x.serial] = x
            groups[0 if x.position>=x.prompt else 1 if x.position else 2].append(k)
        ordered = sum(groups,[])
        if any(x.position+sizes[k]<x.prompt for k in ordered[:-1] for x in [self.live[k]]):
            raise RuntimeError("only the last active prompt may be chunked")
        replies = self.launch(ordered,sizes)
        samples = {}
        for sent,post,ack,feedback in replies:
            f,z = sent[0],post[0]
            if f.slots!=z.slots:
                raise RuntimeError("different slot mapping across PP groups")
            for r,slot,c in zip(f.batch.requests,f.slots,feedback.commits,strict=True):
                x = serials[c.request_id]
                if (x.key in samples or r.history!=x.position or r.length!=sizes[x.key]
                        or x.slot not in (-1,slot) or c.position!=r.end):
                    raise RuntimeError("commit does not match scheduled token range")
                x.position,x.slot = c.position,slot
                x.delivered += int(c.token is not None)
                x.done = c.finished or x.delivered>=x.limit or x.position==CONTEXT
                samples[x.key] = [] if c.token is None else [c.token]
        if samples.keys()!=sizes.keys():
            raise RuntimeError("missing device output")
        shape = [(o[0][0].batch.graph,o[0][0].batch.n) for o in replies]
        if tokens or shape!=self.last_shape:
            log.info("Mega iteration %d decode=%d prefill=%d admitted=%d graph/rows=%s",
                     self.ch.seq,len(groups[0]),len(order)-len(groups[0]),len(tokens),shape)
        self.last_shape = shape
        return samples


@contextmanager
def resident():
    if sha256(LIB.read_bytes()).hexdigest()!=VERSION:
        raise RuntimeError("Expected the verified 9d00feba library")
    weights = Weights()
    with devices(LIB,joint=True) as ranks,ports(ranks) as mapped,ThreadPoolExecutor(2) as workers:
        left = workers.submit(Stage,ranks[:4],weights,None,joint=True)
        back = BackStage(ranks[4:],weights,joint=True)
        replica = Replica(left.result(),back,mapped)
        try:
            list(workers.map(lambda s:s.start(),replica.stages))
            log.info("Mega resident %s ready on PP0 1,3,5,7 and PP1 8,9,10,11",VERSION)
            yield replica
        finally:
            for stage in replica.stages:
                if all(s.active and s.seq==s.acknowledged for s in stage.sessions):
                    stage.stop()
