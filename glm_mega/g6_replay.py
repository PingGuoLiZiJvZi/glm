"""G6 PP0 local-peer replay between drained test cases.

Select G6 in the stage case list to preload both paths. The smaller
pools are logical limits within the preallocated cache. Both release ACKs
and the sampled IDs are supplied by the local peer. This is not PP1 timing.
"""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import torch

from .admission import Card
from .g6_inputs import IDS, LENGTHS, STEPS, feedback, plan, streams
from .protocol import Boundary
from .replay_inputs import identity
from .scheduling import Scheduler
from .snapshot import compare, read
from .verify_front import verify


I = torch.int32


def _same_owner(before, after):
    """Check arithmetic invariance across regrouping before device launch."""
    left, x, _ = before
    right, y, _ = after
    parts = [Boundary.unpack([data[f"shard.{i}"] for i in range(4)]) for data in (x,y)]
    start = 0
    for j,r in enumerate(right.requests):
        k = next(i for i,s in enumerate(left.requests) if s.request_id == r.request_id)
        if replace(left.requests[k],last=r.last) != r:
            raise ValueError("G6 regrouped owner history differs")
        off = sum(s.length for s in left.requests[:k])
        a, b = slice(off,off+r.length), slice(start,start+r.length)
        start += r.length

        def check(layer,name,u,v):
            compare(right.batch_id,layer,f"G6 owner {r.request_id} {name}",u,v)

        check(0,"input",x["input"][a],y["input"][b])
        for layer in range(24):
            fields = ["attn.output","ffn.pre","ffn.output"]
            if layer >= 3:
                fields += ["router","ids","prob"]
            if layer%4 == 3:
                fields.append("selected")
            for field in fields:
                key = f"{layer}.{field}"
                check(layer,key,x[key][a],y[key][b])
            for rank in range(4):
                if layer%4 == 3:
                    for field in ("kv","pools","tail"):
                        key = f"{rank}.{layer}.{field}"
                        check(layer,key,x[f"{key}.{k}"],y[f"{key}.{j}"])
                else:
                    for field in ("conv","vk"):
                        key = f"{rank}.{layer}.{field}"
                        check(layer,key,x[key][k],y[key][j])
        for name in ("hidden","residual","post","comb"):
            check(23,name,getattr(parts[0],name)[a],getattr(parts[1],name)[b])


def _schedule(logs,pages,sources):
    """Forecast both TP groups on the CPU. Only the resident admits work."""
    cpu = Scheduler([[Card(1<<36,pages)]*4 for _ in range(2)])
    for rid,tokens in zip(IDS,logs,strict=True):
        cpu.enqueue(rid,tokens,generation=1,max_new_tokens=2)
    commands = [("run",0,None),("blocked",None,None)]
    if pages == 11:
        commands += [("release",None,0),("release",None,None),("run",1,None),
                     ("run",2,1),("run",3,2),("drained",None,3)]
    else:
        commands += [("run",1,0),("drained",None,1)]
    for action,step,ack in commands:
        epoch = confirmed = 0
        if cpu.release:
            epoch = cpu.release.epoch
            confirmed = 1 if action == "release" else 2
            cpu.confirm_release(epoch,confirmed-1)
        cap = 1 if confirmed == 2 else 8192
        if ack is not None:
            cpu.commit(sources[ack][0])
        dispatch = None if action == "drained" else cpu.next_batch(row_limit=cap)
        if action == "release":
            if (not cpu.release or cpu.release.owners != tuple((i,1) for i in IDS[:2])
                    or dispatch or cpu.flights):
                raise ValueError("G6 CPU did not select the two small owners")
        elif action == "run":
            fb, _, (batch,data,_) = sources[step]
            if (not dispatch or replace(dispatch.batch,requests=tuple(
                    replace(r,pages=()) for r in dispatch.batch.requests)) != batch
                    or dispatch.tokens != tuple(data["input"].tolist())
                    or dispatch.rebuilding != (IDS[:2] if step == 2 else ())):
                raise ValueError(f"G6 CPU admission differs at {pages}/{step}")
            fb.validate(batch)
        elif action == "blocked":
            if dispatch or cpu.release or set(cpu.flights) != {0}:
                raise ValueError("G6 CPU released in-flight pages")
        elif cpu.active or cpu.flights or cpu.waiting or len(cpu.delivered) != 6:
            raise ValueError("G6 did not finish all three owners")
        forecast = cpu.decision["plan"]
        if ack == 0:
            gap = 14-pages
            if (forecast["pages"] != 14 or any(m["pages"] != gap
                    for group in forecast["missing"] for m in group)):
                raise ValueError("wrong G6 growth on one or more ranks")
        yield cpu,action,step,ack,dict(row_limit=cap,release_epoch=epoch,confirmed=confirmed,
                                      kind=2 if action == "drained" else 1)


class G6Replay:
    def __init__(self,root):
        root = Path(root)
        self.files = {root/"inputs.json":identity(root/"inputs.json")}
        self.logs = streams(root)
        digest = sha256((root/"inputs.json").read_bytes()).hexdigest()
        self.cases = [(root/f"G6-{p}",steps) for p,steps in STEPS.items()]
        self.sources = {}
        first = config = code = None
        for pages,(directory,steps) in zip(STEPS,self.cases,strict=True):
            rows = self.sources[pages] = {}
            for step in steps:
                src = directory/f"{step}.safetensors"
                dst = directory/f"ordered-{step}.safetensors"
                self.files[src],self.files[dst] = identity(src),identity(dst)
                if pages == 11 and step == 0:
                    for f in (src,dst):
                        if self.files[f] != self.files[root/"G6-14"/f.name]:
                            raise ValueError("G6 first snapshots must be shared")
                    rows[0] = self.sources[14][0]
                    continue
                batch,data,meta = read(src)
                ref = read(dst)
                expected,ids = plan(self.logs,pages,step,first)
                if config is None:
                    config,code = meta["config"],ref[2]["code"]
                if (batch != expected or ref[0] != batch or meta["config"] != config
                        or config.get("inputs.json") != digest or ref[2]["source"] != config
                        or ref[2]["code"] != code or ref[2].get("prefix")
                        or ref[2].get("kda_order","serial") != "serial"):
                    raise ValueError(f"incorrect G6 source, batch or order in {src}")
                compare(step,0,"G6 CPU input",ids,data["input"])
                compare(step,0,"G6 ordered input",ids,ref[1]["input"])
                fb = feedback(batch,data,meta)
                rows[step] = fb,meta["budget"],ref
                if not step:
                    first = fb
                del data
        baseline, pressure = self.sources[14], self.sources[11]
        for step in (1,2,3):
            _same_owner(baseline[int(step != 2)][2],pressure[step][2])
        if baseline[1][0].commits != pressure[3][0].commits + pressure[1][0].commits:
            raise ValueError("G6 resumed output differs from uninterrupted decoding")
        # Materialize only immutable assertions. The live CPU scheduler is
        # rebuilt for lockstep checking during replay.
        for p,records in self.sources.items():
            for _ in _schedule(self.logs,p,records):
                pass
        self.unique_files = len(set(self.files.values()))-1
        self._check_files()

    def _check_files(self):
        for path,key in self.files.items():
            if identity(path) != key:
                raise ValueError(f"G6 source was replaced: {path}")

    def run(self,stage):
        if stage.replay is not self and getattr(stage.replay, "g6", None) is not self:
            raise ValueError("G6 requires its own preloaded replay instance")
        self._check_files()
        for pages,(directory,_) in zip(STEPS,self.cases,strict=True):
            trial = _Trial(stage,directory,pages,self.logs,self.sources[pages])
            try:
                trial.execute()
            except Exception:
                trial.drain()
                raise


class _Trial:
    def __init__(self,stage,directory,pages,logs,sources):
        self.stage,self.directory,self.pages = stage,directory,pages
        self.logs,self.sources = logs,sources
        self.pending = None
        self.events = []
        self.previous = [{} for _ in range(4)]
        sessions = self.stage.sessions
        if (stage.depth != 24 or len(sessions) != 4 or len({s.page_limit for s in sessions}) != 1
                or any(not s.active or s.seq != s.acknowledged or s.users or s.allocations
                       or s.submissions or s.slots < 3 or s.limit < sum(LENGTHS)
                       or s.page_limit < 14 for s in sessions)):
            raise ValueError("G6 requires four empty, acknowledged PP0 sessions")
        self.base = sessions[0].page_limit-pages
        for s in sessions:
            if (s.dev.get(s.counter,256,I).any()
                    or not torch.equal(s.dev.get(s.free,s.page_limit,I),torch.arange(s.page_limit,dtype=I))):
                raise ValueError("G6 cannot reserve pages on a live snapshot")

    def drain(self):
        # Failure only. Finish the local peer transaction without advancing
        # into another graph or resetting the evidence needed for diagnosis.
        if not all(s.active and s.seq == s.acknowledged and not s.submissions
                   for s in self.stage.sessions):
            return
        counters = [s.dev.get(s.counter,10,I).tolist() for s in self.stage.sessions]
        c = counters[0]
        if any(row != c for row in counters):
            return
        if self.pending and c[2] == 1 and c[7] == 1 and c[8] == self.pending.batch_id:
            self.stage.command(kind=2,feedback=self.pending)
        elif c[2] == c[7] == 0 and c[3] > 0 and c[5] in (0,1):
            self.stage.command(kind=2,release_epoch=c[3],confirmed=3-c[5])

    def inspect(self,cpu,out,confirmed):
        requested = {rid for rid,_ in cpu.release.owners} if cpu.release else set()
        count = sum(len(p.pages) for p in cpu.active.values())
        occupancy = [self.base+count,len(cpu.active),len(cpu.flights),cpu.release.epoch if cpu.release else 0]
        if out.status[6:10] != occupancy:
            raise ValueError(f"G6 expected pool counters {occupancy}, got {out.status[6:10]}")
        expected = []
        for slot,(rid,n) in enumerate(zip(IDS,LENGTHS,strict=True)):
            live = rid in cpu.active
            p = cpu.active.get(rid) or cpu.waiting.get(rid)
            status = 3 if not p else 0 if not live else 4 if rid in requested else 2 if p.pending else 1
            sent = sum(i == rid for i,_,_ in cpu.delivered)
            expected.append([status,slot if live else -1,p.committed if p else n+1,n,
                             (p.rebuild_to or 0) if p else 0,2,(p.pending or 0) if p else 0,
                             rid,0,1,0,n+2,sent])
        for rank,s in enumerate(self.stage.sessions):
            state = s.state()
            compare(s.seq,"G6","owners",torch.tensor(expected,dtype=I),
                    state[:,[0,1,2,3,4,5,6,8,9,10,11,14,15]])
            counter = s.dev.get(s.counter,256,I).tolist()
            if (counter[:4] != occupancy or counter[6] != 3
                    or counter[7] != int(bool(cpu.flights))
                    or (cpu.release and counter[5] != confirmed)
                    or [i for i,v in enumerate(counter[32:32+s.slots]) if v] !=
                      [i for i,x in enumerate(IDS) if x in cpu.active]):
                raise ValueError(f"G6 rank {rank} incorrect release, bank or slot")
            if cpu.flights and (counter[8] != self.pending.batch_id or
                    any(state[IDS.index(i),7].item() != self.pending.batch_id
                        for i,p in cpu.active.items() if p.pending)):
                raise ValueError("G6 incorrect pending batch")
            table = s.dev.get(s.pages,(3,8192),I)
            owned = {i:table[IDS.index(i),:len(p.pages)].tolist() for i,p in cpu.active.items()}
            free = s.dev.get(s.free,s.page_limit,I).tolist()
            live_pages = [page for ids in owned.values() for page in ids]
            if (free[:self.base] != list(range(self.base))
                    or sorted(live_pages + free[self.base+count:]) != list(range(self.base,s.page_limit))):
                raise ValueError("G6 corrupt reserved pages, free list or page alias")
            for rid,old in self.previous[rank].items():
                if rid in owned and owned[rid][:len(old)] != old:
                    raise ValueError("G6 a retained prefix moved before release")
            self.previous[rank] = owned
            for i,(ptr,size) in enumerate(s.allocations):
                tokens = self.logs[i] + tuple(t for rid,_,t in cpu.delivered if rid == IDS[i])
                if size != LENGTHS[i]+2 or len(tokens)>size:
                    raise ValueError("incorrect G6 token capacity")
                compare(s.seq,"G6",f"token log {i}",torch.tensor(tokens,dtype=I),
                        s.dev.get(ptr,len(tokens),I))

    def execute(self):
        stage = self.stage
        for s in stage.sessions:
            s.dev.put(torch.tensor([self.base],dtype=I),s.counter)
            for i,(rid,tokens) in enumerate(zip(IDS,self.logs,strict=True)):
                if s.offer(rid,tokens,1,2) != i:
                    raise ValueError("G6 inconsistent offer order")
        for cpu,action,step,ack,args in _schedule(self.logs,self.pages,self.sources):
            bid = stage.steps
            outcomes = stage.command(batch_id=bid,feedback=self.pending if ack is not None else None,**args)
            o = outcomes[0]
            if ack is not None:
                self.pending = None
            if o.action != action:
                raise ValueError(f"G6 expected {action}, got {o.action}")
            event = dict(action=action,step=step,ack=ack,pages=o.status[6]-self.base,
                         active=o.status[7],flights=o.status[8],epoch=o.status[9],**args)
            if ack == 0:
                event["forecast"] = cpu.decision["plan"]
            self.events.append(event)
            if action != "run":
                event["control_us"] = [(v.trace[-1]-v.trace[0])/50 for v in outcomes]
                self.inspect(cpu,o,args["confirmed"])
                continue
            fb,budget,ref = self.sources[step]
            expected = replace(ref[0],batch_id=bid)
            if o.batch != expected:
                raise ValueError(f"G6 expected {expected}, got {o.batch}")
            self.pending = replace(fb,batch_id=bid)
            rebuilt = expected.n if step == 2 else 0
            path = str(self.directory/f"ordered-{step}.safetensors")
            phase = ("first" if all(r["graph"] != expected.graph for r in stage.reports) else
                     "switch" if stage.reports[-1]["graph"] != expected.graph else "steady")
            try:
                owners = tuple(IDS.index(r.request_id) for r in expected.requests)
                if o.slots != owners or o.owners != owners or o.status[11] != 0:
                    raise ValueError("G6 invalid slot mapping, owner or bank")
                self.inspect(cpu,o,args["confirmed"])
                ordered = verify(stage.programs,o.batch,self.directory,step,
                                 frozen=ref,slots=o.slots,bank=o.status[11])
            except Exception as exc:
                stage.record(outcomes,ref[2]["budget"],self.directory.name,phase,path,str(exc),
                             rebuilt=rebuilt)
                raise
            stage.record(outcomes,ordered,self.directory.name,phase,path,rebuilt=rebuilt)
            record = stage.reports[-1]
            record.update(g6_step=step,slots=o.slots,bank=o.status[11],g6_available=self.pages,
                          cpu_plan=budget,cpu_limit_ms=budget["pp0"]["ms"]/0.8,
                          feedback=[vars(c) for c in fb.commits])
        eos = [c.request_id for fb,_,_ in self.sources.values() for c in fb.commits if c.finished]
        stage.reports[-1].update(g6_control=self.events,g6_eos=eos,
                                 g6_at_limit=[i for i in IDS if i not in eos])
        if self.pending or any(not s.active or s.seq != s.acknowledged or s.submissions
                               for s in stage.sessions):
            raise ValueError("G6 cannot restore while a publication is pending")
        # inspect() checked every rank and the exact free set after drain.
        for s in stage.sessions:
            s.dev.put(torch.zeros(1,dtype=I),s.counter)
        stage.clear_replay()
        print(self.directory.name,"drained, EOS",eos or "none","delivered",len(cpu.delivered),flush=True)
