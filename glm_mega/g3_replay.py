"""PP0 G3 local-peer replay inside an already running four-rank Stage.

Load G3 steps 0..4 with ReplayInputs before starting the resident kernel.
Sessions need capacity >= 258 for the whole offer log, but still have 128
active slots and exactly two publication banks. No session reset is allowed
between partial replacement, drain and refill.
"""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import torch

from .g3_inputs import CAPACITY, STEPS, checked_feedback, offers, plan
from .inputs import load
from .resident import halves
from .snapshot import compare
from .verify_front import verify


def _sources(replay, directory):
    replay.check_files(directory)
    inputs = directory.parent/"inputs.json"
    digest = sha256(inputs.read_bytes()).hexdigest()
    queue = offers(load(inputs)[0])
    sources = {}
    first = config = None
    for step in STEPS:
        (batch,data,meta), ref = replay.records[directory,step]
        expected, ids = plan(queue,step,first)
        if config is None:
            config = meta["config"]
        if (batch != expected or ref[0] != batch or config != meta["config"]
                or config.get("inputs.json") != digest or ref[2]["source"] != config
                or ref[2].get("prefix") or ref[2].get("kda_order","serial") != "serial"):
            raise ValueError(f"G3 step {step} wrong batch, source or ordered state")
        compare(step,0,"G3 CPU input",ids,data["input"])
        compare(step,0,"G3 ordered input",ids,ref[1]["input"])
        fb = checked_feedback(batch,data,meta)
        if step == 0:
            first = fb
        sources[step] = fb,meta["budget"],ref
    return queue, sources


class _Replay:
    def __init__(self, stage, directory, queue, sources):
        self.stage, self.directory = stage, directory
        self.queue, self.sources = queue, sources
        self.index = {item.rid:i for i,item in enumerate(queue)}
        self.offered = 0
        self.live = {}
        self.committed = {}
        self.delivered = {item.rid:[] for item in queue}
        self.eos = set()
        self.capped = set()
        self.events = []
        if (stage.depth != 24 or len(stage.sessions) != 4 or len(self.index) != CAPACITY
                or any(s.capacity < CAPACITY or s.slots != 128 or s.page_limit < 129
                       or s.users or not s.active or s.seq != s.acknowledged for s in stage.sessions)):
            raise ValueError("G3 requires four empty, live PP0 sessions with 258 offer records")

    def offer(self, stop):
        for i in range(self.offered,stop):
            item = self.queue[i]
            for s in self.stage.sessions:
                if s.offer(item.rid,item.tokens,1,item.limit) != i:
                    raise ValueError("G3 rank offer order differs")
        self.offered = stop

    def command(self, action, *, ack=None, kind=1):
        feedback = None if ack is None else self.live[ack][1]
        outcomes = self.stage.command(feedback=feedback,kind=kind,batch_id=self.stage.steps)
        o = outcomes[0]
        if feedback is not None:
            del self.live[ack]
            for c in feedback.commits:
                rid = c.request_id
                self.committed[rid] = c.position
                self.delivered[rid].append(c.token)
                if c.finished:
                    self.eos.add(rid)
                elif len(self.delivered[rid]) == self.queue[self.index[rid]].limit:
                    self.capped.add(rid)
        if o.action != action:
            raise ValueError(f"G3 expected {action}, got {o.action}")
        self.events.append(dict(action=action,ack_step=ack,offered=self.offered,
                                pages=o.status[6],active=o.status[7],flights=o.status[8]))
        return outcomes

    def inspect(self, o, current=None):
        pending, banks, used = {}, set(), set()
        for step, (flight, _) in self.live.items():
            bank = flight.status[11]
            if bank in banks or used.intersection(flight.slots):
                raise ValueError("G3 aliased live bank or slot")
            banks.add(bank)
            used.update(flight.slots)
            for r, slot in zip(flight.batch.requests, flight.slots, strict=True):
                pending[r.request_id] = slot, r.end, flight.batch.batch_id
            if step != current and current is not None:
                # The new graph overwrites the ordinary audit scratch. A held
                # boundary, however, must still match its own frozen batch.
                ref = self.sources[step][2][1]
                for p in self.stage.programs:
                    x = ref[f"shard.{p.r}"]
                    compare(step,23,f"G3 held bank {bank} rank {p.r}",x,
                            p.dev.get(p.shards[bank],x.shape,x.dtype))
        pages = sum((end+127)//128 for _,end,_ in pending.values())
        if (len(pending) != len(used) or len(used) > 128
                or o.status[6:9] != [pages,len(used),len(self.live)]):
            raise ValueError("G3 occupancy differs from pending owners")
        records = []
        for item in self.queue[:self.offered]:
            rid = item.rid
            done = rid in self.eos or rid in self.capped
            if (done and rid in pending) or (rid in self.committed and not done and rid not in pending):
                raise ValueError("G3 owner unexpectedly removed or readmitted")
            slot, end, _ = pending.get(rid,(-1,0,0))
            records.append([2 if end else 3 if done else 0,slot,self.committed.get(rid,0),
                            len(item.tokens),item.limit,end,*halves(rid),1,0,len(self.delivered[rid])])
        wanted = torch.tensor(records,dtype=torch.int32)
        for s in self.stage.sessions:
            actual = s.state()
            compare(s.seq,"G3","owner",wanted,actual[:,[0,1,2,3,5,6,8,9,10,11,15]])
            if pending:
                table = s.dev.get(s.pages,(s.slots,8192),torch.int32)
                physical = []
                for rid, (slot,end,batch_id) in pending.items():
                    if actual[self.index[rid],7].item() != batch_id:
                        raise ValueError("G3 incorrect pending batch")
                    physical.extend(table[slot,:(end+127)//128].tolist())
                if min(physical)<0 or max(physical)>=s.page_limit or len(set(physical))!=pages:
                    raise ValueError("G3 cross-flight page alias or invalid page")

    def run_batch(self, step, ack=None):
        stage = self.stage
        fb, cpu, ref = self.sources[step]
        expected = replace(ref[0],batch_id=stage.steps)
        previous = self.live[ack][0] if ack is not None else None
        outcomes = self.command("run",ack=ack)
        o = outcomes[0]
        if o.batch != expected:
            raise ValueError(f"G3 step {step} unexpected descriptor {o.batch} vs {expected}")
        self.live[step] = o,replace(fb,batch_id=expected.batch_id)
        path = self.directory/f"ordered-{step}.safetensors"
        phase = ("first" if all(r["graph"] != expected.graph for r in stage.reports) else
                 "switch" if stage.reports[-1]["graph"] != expected.graph else "steady")
        try:
            if o.owners != tuple(self.index[r.request_id] for r in expected.requests):
                raise ValueError("G3 incorrect row ownership")
            if previous is not None:
                old = dict(zip(previous.owners,previous.slots,strict=True))
                if (not set(o.slots).issubset(previous.slots)
                        or any(old[i] != slot for i,slot in zip(o.owners,o.slots,strict=True) if i in old)):
                    raise ValueError("G3 survivor moved or wrong slot reused")
            self.inspect(o,current=step)
            budget = verify(stage.programs,o.batch,self.directory,step,
                            frozen=ref,slots=o.slots,bank=o.status[11])
        except Exception as exc:
            stage.record(outcomes,ref[2]["budget"],"G3",phase,str(path),str(exc))
            raise
        stage.record(outcomes,budget,"G3",phase,str(path))
        stage.reports[-1].update(g3_step=step,bank=o.status[11],slots=o.slots,
            live_steps=list(self.live),cpu_plan=cpu,cpu_limit_ms=cpu["pp0"]["ms"]/0.8,
            feedback=[vars(c) for c in fb.commits])

    def control(self, action, ack=None):
        o = self.command(action,ack=ack,kind=1 if ack is None else 2)[0]
        self.inspect(o)

    def execute(self):
        self.offer(130)
        self.run_batch(0)
        self.run_batch(1)
        self.control("blocked")
        self.run_batch(2,ack=0)
        self.control("blocked",ack=2)
        self.control("drained",ack=1)
        self.offer(CAPACITY)
        self.run_batch(3)
        self.run_batch(4)
        self.control("blocked",ack=3)
        self.control("drained",ack=4)
        if self.eos | self.capped != self.index.keys() or self.eos & self.capped:
            raise ValueError("G3 incomplete final feedback")
        for s in self.stage.sessions:
            for item, (ptr,size) in zip(self.queue,s.allocations,strict=True):
                log = torch.tensor([*item.tokens,*self.delivered[item.rid]],dtype=torch.int32)
                if size != len(item.tokens)+item.limit or len(log)>size:
                    raise ValueError("G3 incorrect token capacity")
                compare(s.seq,"G3",f"token log {item.rid}",log,s.dev.get(ptr,len(log),log.dtype))
        self.stage.reports[-1].update(g3_control=self.events,g3_eos=sorted(self.eos),
                                      g3_at_limit=sorted(self.capped))
        print("G3 drained and refilled 128, EOS",sorted(self.eos) or "none",
              "at length limit",len(self.capped),flush=True)
        self.stage.clear_replay()


def run(stage, directory):
    """Use only validated reference feedback, including when draining after a failure."""
    directory = Path(directory)
    test = _Replay(stage,directory,*_sources(stage.replay,directory))
    try:
        test.execute()
    finally:
        if all(s.active and s.seq == s.acknowledged for s in stage.sessions):
            for _, fb in test.live.values():
                stage.command(kind=2, feedback=fb)
