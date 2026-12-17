"""PP0 resident plan with shared pages and independent local peer replay."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic, perf_counter_ns

import torch

from .device import available
from .front import Exchange
from .protocol import Batch, Feedback, ROW_BYTES
from .resident import Session, Publication, freeze
from .routed import Routed
from .snapshot import compare
from .replay_inputs import ReplayInputs
from .timing import Span, measure_batch
from .verify_front import pending_snapshots, verify
from .weights import Weights


class Paged(Routed):
    def __init__(self,dev,w,size,slots,exchange,page_limit):
        super().__init__(dev,w,size,slots,exchange)
        self.page_limit=page_limit
        self.pages_by_layer={}
        self.audit={}
        self.page_ptr=dev.put(torch.full((slots,8192),-1,dtype=torch.int32))

    def paged(self,batch,initial):
        d=self.dev
        alloc=d.alloc(self.page_limit*128*1024),d.alloc(self.page_limit*32*256),d.alloc(self.slots*3072)
        self.pages_by_layer[self.layer]=alloc
        return *alloc,self.page_ptr,8192

    def scratch(self,name,width,dtype=torch.bfloat16,rows=None):
        if name in ("ids","prob","selected"):
            ptr=super().scratch((self.layer,name),width,dtype,rows)
            self.audit[self.layer,name]=ptr
            return ptr
        return super().scratch(name,width,dtype,rows)

    def memory_report(self):
        self.dev.select()
        free,total=available(self.dev.acl)
        sizes=dict(self.dev.memory)
        e=self.exchange
        transport=[e.control[self.r],self.session.links,self.session.link_status]
        if hasattr(self,"peer_allocation"):
            transport.append(self.peer_allocation)
        else:
            transport.extend([*[v[self.r] for v in e.values+e.parts],*self.shards])
        state=[self.page_ptr,*[v[0] for v in self.state.values()],
               *[p for pp in self.pages_by_layer.values() for p in pp]]
        s=self.session
        controller=[s.queue,s.counter,s.free,s.commands,s.owners,s.done,s.status,s.trace,s.req,s.acks,s.curve]
        controller.append(self.ticket)
        graphs=[self.plan,*[int(t[0]) for t in self.dev.get(self.plan,(17,4),torch.int64) if t[0]]]
        work=[*self.buffers.values(),self.ids,self.error]
        controller.extend(getattr(s,"input_headers",()))
        categories=dict(state=state,transport=transport,scheduling=controller,graphs=graphs,workspace=work)
        by_kind={k:sum(sizes.pop(p) for p in set(v)) for k,v in categories.items()}
        by_kind["weights"]=sum(sizes.values())
        return dict(physical=self.dev.physical,available_start=self.dev.free,free=free,total=total,
                    bytes=by_kind,allocated=sum(by_kind.values()),pages=self.page_limit,slots=self.slots)


class PP0(Paged):
    def __init__(self,dev,w,size,slots,exchange,page_limit,depth,*,offers=256,joint=False):
        super().__init__(dev,w,size,slots,exchange,page_limit)
        self.joint=self.joint_front=joint
        self.live_combine=joint
        # Allocation-time geometry only. No command exists until the device
        # has admitted a request and scattered the actual token stream.
        boundary=self.layers(torch.zeros(1,dtype=torch.int32),depth,batch=True)
        self.publish(boundary,double=True)
        if depth==24:
            from .kda_blocks import bind_chunks
            bind_chunks(self,prefetch=joint)
        freeze(self,size)
        # Allow for the offline verifier reading and saving all four
        # ranks' full histories between commands. Only the empty queue
        # watchdog is extended. Each RUN keeps its own measured time span.
        self.session=Session(self,slots,page_limit,limit=size,page_table=self.page_ptr,
                             capacity=offers,timeout_ticks=12_000_000_000)


def compare_front(programs, batch, root, depth, *, bank):
    from safetensors.torch import load_file
    for p in programs:
        v=load_file(root/f"front{depth}-{batch.batch_id}-{p.r}.safetensors")
        compare(batch.batch_id,depth-1,f"rank{p.r}.shard",v["shard"],
                p.dev.get(p.shards[bank],batch.n*(ROW_BYTES//4),torch.uint8))
        for (i,key),ptr in p.audit.items():
            expected=v[f"{i}.{key}"]
            compare(batch.batch_id,i,key,expected,p.dev.get(ptr,expected.shape,expected.dtype))
        for key,(ptr,_,dtype) in p.state.items():
            compare(batch.batch_id,key,"state",v[key],p.dev.get(ptr,v[key].shape,dtype))


class Stage:
    def __init__(self,ranks,weights,replay,*,size=8192,slots=128,pages=8192,depth=24,joint=False):
        self.depth=depth
        self.ranks=ranks
        self.steps=0
        self.replay=replay
        self.version=sha256(Path(ranks[0].library._name).read_bytes()).hexdigest()
        self.handoff_workers=None
        start=monotonic()
        self.exchange=Exchange(ranks,size)
        offers=256
        if replay is not None and any(directory.name=="G3" for directory,_ in replay.cases):
            from .g3_inputs import CAPACITY
            offers=max(offers,CAPACITY)
        def build(d):
            return PP0(d,weights,size,slots,self.exchange,pages,depth,offers=offers,joint=joint)
        with ThreadPoolExecutor(max_workers=4) as pool:
            self.programs=list(pool.map(build,ranks))
        self.sessions=[p.session for p in self.programs]
        self.publication=Publication(self.sessions)
        for p,ticket in zip(self.programs,self.publication.tickets,strict=True):
            p.ticket=ticket
        self.load=monotonic()-start
        self.memory=[p.memory_report() for p in self.programs]
        self.reports=[]
        print("resident load seconds",self.load,"SHA256",self.version,"memory",self.memory,flush=True)

    def command(self,**kwargs):
        plans=[s.prepare(**kwargs) for s in self.sessions]
        self.publication.submit(plans)
        outcomes=[s.collect() for s in self.sessions]
        o=outcomes[0]
        if any((v.action,v.slots,v.owners,v.status[:10])!=(o.action,o.slots,o.owners,o.status[:10])
               for v in outcomes):
            raise ValueError("rank admission differs")
        if o.action=="run":
            bank=o.status[11]
            if bank not in (0,1) or any(
                    v.status[11:15]!=[bank,v.batch.batch_id,s.acknowledged,v.batch.n*(ROW_BYTES//4)]
                    for s,v in zip(self.sessions,outcomes,strict=True)):
                raise ValueError("incorrect PP0 boundary publication")
            self.steps+=1
            Batch.agree([v.batch for v in outcomes])
            self.exchange.check(self.ranks,self.steps*self.depth*2)
            for p in self.programs:
                if p.dev.get(p.error,1,torch.int32).item():
                    raise ValueError("invalid token")
        return outcomes

    def start(self):
        start=monotonic()
        for s in self.sessions:
            s.start()
        assert self.command()[0].action=="idle"
        for s in self.sessions:
            s.check_links()
        self.startup=monotonic()-start
        print("resident startup seconds",self.startup)
        self.calibrate()

    def calibrate(self):
        # The control probe measures 50 MHz. Bound offsets by surrounding
        # each device's idle trace with a host send/ack monotonic interval.
        self.clock=[]
        anchors=[]
        for s in self.sessions:
            intervals=[]
            for _ in range(4):
                o=s.command(kind=2)
                if o.action!="drained":
                    raise ValueError("cannot calibrate while busy")
                intervals.append((o.issued_ns-20*o.trace[0],o.received_ns-20*o.trace[-1]))
            lo,hi=max(x for x,y in intervals),min(y for x,y in intervals)
            if lo>hi:
                raise ValueError(f"inconsistent clock offsets {intervals}")
            self.clock.append((lo,hi))
            anchors.append((20*o.trace[0],lo,hi))
        self.clock_anchor=anchors
        if not hasattr(self,"clock_initial"):
            self.clock_initial=anchors
        print("clock uncertainty us",[(b-a)/2e3 for a,b in self.clock])

    def clear_replay(self,paused=(),*,reserved=0):
        # Between independent test cases restore the empty admission snapshot.
        # Tickets continue monotonically and the entry never stops.
        for s in self.sessions:
            # A nonfinal prompt is paused at the saved position. Only this
            # local replay snapshot may be reset with a paused, ACKed owner.
            expected=[reserved+sum((r.end+127)//128 for r in paused),len(paused),0,0]
            if s.acknowledged!=s.seq or s.dev.get(s.counter,4,torch.int32).tolist()!=expected:
                raise ValueError("pending owner during restore")
            s.dev.put(torch.zeros(256,dtype=torch.int32),s.counter)
            s.dev.put(torch.arange(s.page_limit,dtype=torch.int32),s.free)
            s.users.clear()
            s.allocations.clear()

    def record(self,outcomes,plan,scenario,phase,ref,failure=None,*,rebuilt=0,ack=None):
        scope="pp1" if ack is not None else "pp0"
        spans=[]
        detail=[]
        for p,o,(lo,hi) in zip(self.programs,outcomes,self.clock):
            offset=(lo+hi)//2
            traces=[o.trace[0],*o.trace[3:]]
            spans.append(Span(o.batch.batch_id,scope,p.dev.physical,
                              offset+20*traces[0],offset+20*traces[-1]))
            costs=Counter()
            for label,t,u in zip(p.graph_labels[o.batch.graph]+["publish"],traces[:-1],traces[1:],strict=True):
                costs[label.split(".")[-1]]+=(u-t)/50000
            detail.append(dict(rank=p.r,ms=(traces[-1]-traces[0])/50000,
                              by_op=dict(costs),interval=traces))
        b=outcomes[0].batch
        d=sum(r.decode for r in b.requests)
        report=measure_batch(plan,spans,b,scope=scope,version=self.version,
            timebase="monotonic host brackets, 50 MHz device",scenario=scenario,phase=phase,
            reference=ref,prefill=b.n-d-rebuilt,rebuilt=rebuilt,generated=b.y if ack else 0,
            first_tokens=sum(r.sample and not r.decode for r in b.requests) if ack else 0,
            feedback=[vars(c) for c in ack.commits] if ack else None,
            correct=failure is None,first_difference=failure)
        report.update(detail=detail,clock=self.clock,
                      first_graph=all(v["graph"]!=b.graph for v in self.reports),
                      graph_switch=bool(self.reports and self.reports[-1]["graph"]!=b.graph),
                      first_for_case=all(v["scenario"]!=scenario for v in self.reports))
        self.reports.append(report)
        print(scenario,phase,b.batch_id,b.n,b.graph,scope.upper(),"ms",report["ms"],
              "limit",report["limit_ms"],report["status"],"costs",detail[0]["by_op"])

    def run_case(self,directory,steps,phase="first",*,decision=None):
        self.replay.check_files(directory)
        records=[self.replay.records[directory,i] for i in steps]
        (b,data,meta),ref=records[0]
        samples=Counter((r.request_id,r.generation) for (batch,_,_),_ in records
                        for r in batch.requests if r.sample)
        # A sequence can include non-final prompt chunks and a final context
        # row with no sample. The controller requires a positive token limit.
        limit=max(1,max(samples.values(),default=0))
        prompts={}
        lengths=None
        resumed = directory.name=="L1" and b.mode=="prefill"
        if resumed:
            from .inputs import load,sequences
            corpus,cases=load(directory.parent/"inputs.json")
            stream,=sequences(corpus,cases["L1"])
            owner,=b.requests
            if not owner.history or owner.last or owner.end!=len(stream)-1:
                raise ValueError("expected the last nonfinal L1 prompt block")
            key=owner.request_id,owner.generation
            prompts={key:stream}
            lengths={key:len(stream)}
        elif directory.name=="G2":
            from .g2_inputs import prefill_tokens,max_tokens
            prompts=prefill_tokens(directory.parent,directory.name)
            limit=max_tokens()
            lengths={k:16385 for k in prompts}
        elif directory.name.startswith("G1-M"):
            from .g1_inputs import prefill_tokens
            prompts=prefill_tokens(directory.parent,directory.name)
            lengths={k:len(v) for k,v in prompts.items()}
        elif any(not r.decode and not r.last for r in b.requests):
            from .inputs import load,sequences
            corpus,cases=load(directory.parent/"inputs.json")
            rows=cases[directory.name]
            prompts={(r["request_id"],r["generation"]):tokens
                     for r,tokens in zip(rows,sequences(corpus,rows),strict=True)
                     if not r["decode"] and not r["last"]}
        if resumed or b.mode in ("decode","mixed"):
            from .prefix import seed
            state,history=self.replay.seeds[directory,steps[0]]
            def restore_rank(p):
                seed(p,b,state,history,data["input"],limit,prefill_tokens=prompts,
                     prompt_lengths=lengths)
            if self.handoff_workers:
                list(self.handoff_workers.map(restore_rank,self.programs))
            else:
                for p in self.programs:
                    restore_rank(p)
            del state,history
        else:
            if b.mode!="prefill" or len(b.requests)!=1:
                raise ValueError("expected prefill prompt or restored decode snapshot")
            r=b.requests[0]
            tokens=data["input"] if r.last else prompts[r.request_id,r.generation]
            if not r.last:
                cursor=0
                for (part,values,_),_ in records:
                    chunk,=part.requests
                    if (chunk.decode or (chunk.request_id,chunk.generation)!=(r.request_id,r.generation)
                            or chunk.offset!=cursor or chunk.history!=cursor
                            or chunk.last!=(chunk.end==len(tokens))):
                        raise ValueError("incorrect prompt continuation")
                    compare(part.batch_id,0,"prefix",values["input"],
                            torch.tensor(tokens[chunk.offset:chunk.end],dtype=torch.int32))
                    cursor=chunk.end
            for s in self.sessions:
                s.offer(r.request_id,tokens,r.generation,limit)
        reserved = 0
        if decision is not None:
            from .g4_replay import reserve_pages
            reserved = decision["reserve"]
            reserve_pages(self.sessions,reserved)
        feedback=None
        last_by_owner={}
        for step,((expected,data,info),ref) in zip(steps,records,strict=True):
            scenario="G5-prefill" if resumed else directory.name
            if decision is not None:
                scenario="G4-"+decision["condition"]
            if step!=steps[0] and scenario.startswith(("D","C")):
                scenario+="-continuation"
            first=all(v["graph"]!=expected.graph for v in self.reports)
            switched=self.reports and self.reports[-1]["graph"]!=expected.graph
            if first or switched:
                phase="first" if first else "switch"
            feedback_in=feedback
            feedback=Feedback.unpack(expected,bytes(data["control"].tolist()),bytes(data["samples"].tolist()))
            batch_id=self.steps
            expected=replace(expected,batch_id=batch_id)
            feedback=replace(feedback,batch_id=batch_id)
            # G2 fills the entire available row budget after each commit.
            cap=expected.n if prompts and directory.name!="G2" else 8192
            curve=None
            if decision is not None:
                cap,curve=decision["row_limit"],decision["times_ms"]
            outcomes=self.command(feedback=feedback_in,batch_id=batch_id,row_limit=cap,times=curve)
            if decision is not None and any(v.status[4]!=decision["feasible_rows"] for v in outcomes):
                raise ValueError("G4 available row count differs from CPU forecast")
            o=outcomes[0]
            if o.batch!=expected:
                raise ValueError(f"unexpected descriptor {o.batch} vs {expected}")
            for session in self.sessions:
                pending=session.state()
                for index,r in zip(o.owners,expected.requests,strict=True):
                    row=pending[index]
                    if (session.users[index]!=(r.request_id,r.generation) or row[0]!=2
                            or row[2]!=r.history or row[6]!=r.end):
                        raise ValueError("incorrect pending position")
            last_by_owner.update({(r.request_id,r.generation):r for r in expected.requests})
            if self.depth==24:
                reference=directory/f"ordered-{step}.safetensors"
                try:
                    plan=verify(self.programs,o.batch,directory,step,slots=o.slots,save=phase!="steady" and decision is None,
                                frozen=ref,bank=o.status[11])
                except Exception as exc:
                    print("PP0 comparison failed",exc,flush=True)
                    # Discard the failed transaction and drain only this test session.
                    reject=Feedback(o.batch.batch_id,tuple(replace(c,finished=True) for c in feedback.commits))
                    self.command(kind=2,feedback=reject)
                    self.stop()
                    plan=ref[2]["budget"]
                    self.record(outcomes,plan,scenario,phase,str(reference),str(exc))
                    raise
                self.record(outcomes,plan,scenario,phase,str(reference))
                self.reports[-1].update(cpu_plan=info["budget"],
                                        cpu_limit_ms=info["budget"]["pp0"]["ms"]/0.8,
                                        feedback=[vars(c) for c in feedback.commits])
            else:
                compare_front(self.programs,o.batch,directory,self.depth,bank=o.status[11])
                print("compact vs capture exact",o.batch.batch_id,o.batch.n)
            phase="first"
        if self.command(kind=2,feedback=feedback)[0].action!="drained":
            raise ValueError("incomplete drain")
        paused=tuple(r for r in last_by_owner.values() if not r.decode and not r.last)
        for s in self.sessions:
            if set(s.users)!=last_by_owner.keys():
                raise ValueError("unaccounted owner after drain")
            for row,identity in zip(s.state(),s.users,strict=True):
                r=last_by_owner[identity]
                ready=r in paused
                delivered=samples[r.request_id,r.generation]
                if (int(row[0])!=(1 if ready else 3) or int(row[2])!=r.end
                        or int(row[15])!=delivered or int(row[6])):
                    raise ValueError("feedback count or position")
        if directory.name=="L1":
            from .context_check import receipt
            last_input = stream[-1] if resumed else data["input"].item()
            self.reports[-1]["context"]=receipt(self.sessions,expected,feedback,last_input)
        self.clear_replay(paused,reserved=reserved)

    def stop(self):
        if self.command(kind=3)[0].action!="exit":
            raise RuntimeError("in-flight batches remain")
        print("resident drained",self.steps,flush=True)


def attach_baseline(reports,previous):
    """Pair the same request and phase in occurrence order, even after a graph change."""
    from collections import defaultdict,deque
    def key(r):
        fields=("scenario","phase","cards","graph","req","requests","row_map","sample_rows")
        return json.dumps([r[k] for k in fields])
    batches=defaultdict(deque)
    for old in previous:
        if old["scope"]=="pp0" and old["correct"]:
            batches[key(old)].append(old)
    for new in reports:
        matches=batches[key(new)]
        if matches:
            old=matches.popleft()
            new.update(baseline_version=old["version"],baseline_batch=old["batch_id"],
                       baseline_ms=old["ms"],delta_ms=new["ms"]-old["ms"],
                       baseline_limit_ms=old["limit_ms"],baseline_same_work=old["plan"]==new["plan"])


def main():
    import argparse,os
    from .runtime import devices
    from .stage_record import run_name
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact-check",action="store_true")
    parser.add_argument("--library",type=Path,help="exact shared PP0/PP1 library to load")
    parser.add_argument("--handoff-check",action="store_true",
                        help="recheck each frozen PP0 step once, with no snapshot writes or ranking")
    parser.add_argument("--root",type=Path,default=Path("/runs"))
    parser.add_argument("--baseline",type=Path,help="previous PP0 JSON with the same frozen cases")
    parser.add_argument("--g4-report",type=Path,help="reuse same-version M timings for G4")
    parser.add_argument("--run-label", help="distinct verification run on the same library")
    parser.add_argument("--cases",nargs="+",default=["natural-0","P128"])
    args=parser.parse_args()
    if args.handoff_check and (args.compact_check or "G4" in args.cases and not args.g4_report):
        parser.error("handoff checks require full layers and a saved curve for G4")
    version=sha256((args.library or Path("build/libglm_mega.so")).read_bytes()).hexdigest()
    dst=args.root/("pp0-"+run_name(version,args.run_label)+".json")
    if dst.exists():
        raise FileExistsError(f"{dst} already exists, select a new --run-label")
    previous=json.loads(args.baseline.read_text())["reports"] if args.baseline else []
    before=monotonic()
    curve=None
    if args.g4_report:
        from .g4_replay import saved_curve
        curve=saved_curve(args.root,args.g4_report,version)
    with ThreadPoolExecutor(max_workers=6) as readers:
        replay=ReplayInputs(args.root,["natural-0"] if args.compact_check else args.cases,
                            compact=args.compact_check,curve=curve,readers=readers)
    prep=monotonic()-before
    print("validated replay sources",replay.unique_files,"seconds",prep,flush=True)
    w=Weights()
    stage=None
    selection=devices(args.library) if args.library else devices()
    with pending_snapshots() as pending, selection as ranks, ThreadPoolExecutor(max_workers=4) as workers:
        failure=None
        try:
            config=dict(size=128,slots=2,pages=4,depth=5) if args.compact_check else {}
            stage=Stage(ranks,w,replay,**config)
            stage.programs[0].pending_snapshots=pending
            if args.handoff_check:
                stage.handoff_workers=workers
                stage.programs[0].handoff_workers=workers
            launched=monotonic()
            stage.start()
            for directory,steps in replay.cases:
                case=directory.name
                if case=="G6":
                    replay.g6.run(stage)
                    continue
                if case=="G4":
                    from .g4_replay import run as replay_curve
                    replay_curve(stage,directory)
                    continue
                if case=="G3":
                    from .g3_replay import run
                    run(stage,directory)
                    continue
                if args.handoff_check or case in ("natural-0","G2") or case.startswith("G1-"):
                    stage.run_case(directory,steps)
                    continue
                preset=directory/"preset.json"
                # G5 is a single continuation. Each named performance case
                # needs one first observation and three steady observations.
                continuation=(case=="L1" and replay.records[directory,steps[0]][0][0].mode=="prefill")
                for trial in range(1 if continuation else 4):
                    if stage.steps:
                        stage.calibrate()
                    stage.run_case(directory,steps if trial==3 else steps[:1],
                                   "steady" if trial else "first")
                    if preset.is_file():
                        stage.reports[-1]["preset"]=json.loads(preset.read_text())
            stage.stop()
            print("resident seconds",monotonic()-launched,"checked batches",stage.steps,
                  "new snapshots",len(pending),"bytes",
                  sum(t.nbytes for _,_,values,_ in pending for t in values.values()),flush=True)
        except Exception as exc:
            failure=repr(exc)
            print("stage failed",failure,flush=True)
            raise
        finally:
            # Stream synchronization on context exit can itself block after a
            # failed command. Preserve completed work before any more ACL calls.
            if stage and stage.reports:
                attach_baseline(stage.reports,previous)
                with dst.open("x") as stream:
                    json.dump(dict(memory=stage.memory,load_s=stage.load,replay_s=prep,
                                   startup_s=stage.startup,reports=stage.reports,
                                   handoff_check=args.handoff_check,failure=failure),stream,indent=2)
                os.chown(dst,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
            if failure and stage:
                for s in stage.sessions:
                    if s.seq:
                        try:
                            print("last slot",s.progress(),flush=True)
                        except Exception as diagnostic:
                            print("slot read failed",s.dev.rank,repr(diagnostic),flush=True)
    print("controlled exit",stage.steps,flush=True)


if __name__=="__main__":
    main()
