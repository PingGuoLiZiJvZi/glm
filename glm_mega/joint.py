"""Two resident TP groups sharing mapped boundary slots and actual feedback."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic

import torch

from . import back_run
from .back import BackStage
from .back_control import completion, Pressure, reject_overflow
from .back_decode import DecodeBank
from .bridge import Channel,ports
from .budget import PREFILL
from .g4_replay import measured,plans
from .joint_inputs import prepare
from .runtime import devices
from .stage import Stage
from .stage_record import run_name
from .timing import RankClock,Span,measure_batch,link_offsets
from .verify_front import verify
from . import joint_capture

CASES=("G1",*(f"M{n}" for n in PREFILL),"C8192","L4","L1","G5","G2","G3","G4","G6","natural-0")


def timing(front,back,pre,post,ack):
    """Use rank-local clocks for each stage and one pair of offsets per link."""
    b=pre[0].batch.batch_id
    spans=[]
    stamps=[]
    for i,(a,z,c) in enumerate(zip(pre,post,ack,strict=True)):
        off0,off1=(sum(s.clock[i])//2 for s in (front,back))
        start=off0+20*a.trace[0]
        tx=off0+20*a.wire[1]
        rx=off1+20*z.trace[0]
        published=off1+20*z.wire[1]
        end=off0+20*c.trace[-1]
        raw=(start,tx,rx,published,end)
        left,right=(RankClock(s.clock_initial[i],s.clock_anchor[i]) for s in (front,back))
        windows=[left.bounds((a,c)),right.bounds((z,))]
        times=(left.ns(a.trace[0]),left.ns(a.wire[1]),right.ns(z.trace[0]),
               right.ns(z.wire[1]),left.ns(c.trace[-1]))
        offsets=link_offsets(front.clock[i],back.clock[i],windows,
                             times[1]-times[2],times[4]-times[3])
        adjusted,actual=offsets["ns"]
        start,tx,rx,published,end=mapped=tuple(t+o for t,o in zip(
            times,(adjusted,adjusted,actual,actual,adjusted),strict=True))
        card=front.ranks[i].physical
        spans.extend((Span(b,"pp0",card,start,tx),Span(b,"forward",card,tx,rx),
                      Span(b,"pp1",back.ranks[i].physical,rx,published),
                      Span(b,"feedback",card,published,end)))
        stamps.append(dict(pre=a.trace,post=z.trace,ack=c.trace,send=a.wire,receive=z.wire,
                           consume=c.wire,offsets=offsets["ns"],raw=raw,bounds=windows,calibration=offsets,
                           mapped=mapped,probes=[vars(left),vars(right)],
                           host=[(v.issued_ns,v.received_ns) for v in (a,z,c)]))
    return spans,stamps


class Pipeline:
    def __init__(self,front,back,channel,workers):
        self.a,self.z,self.ch=front,back,channel
        self.rows=[]
        self.workers=workers
        self.warm=set()
        self.captures=None

    def check(self,case,j,outputs,phase,*,decision=None,capture=None,events=None,repeat_of=None):
        front,back=capture or (self.a,self.z)
        pre,post,ack,actual=outputs
        step=case.steps[j]
        b,ids,parts,ref,expected,info,cpu=case.records[j]
        batch=pre[0].batch
        seq=batch.batch_id
        if (seq!=len(self.rows) or replace(b,batch_id=seq)!=batch or
                any(o.status[14]!=10260*b.n or o.status[12]!=seq for o in pre)):
            raise ValueError(f"invalid live publication {batch} vs {b}")
        identical=False
        if repeat_of is not None:
            ref_case,ref_seq=repeat_of
            if not (case is ref_case and j==0 and self.rows[ref_seq]["correct"] and
                    self.rows[ref_seq]["front_step"]==step and phase=="steady"):
                raise ValueError("different input or stage state in repeated trial")
            identical=self.compare_states(outputs,prime=False)
        def verify_pre():
            if not identical:
                verify(front.programs,batch,case.path,step,save=False,slots=pre[0].slots,
                       frozen=case.sender[j],bank=pre[0].status[11])
            for s,o in zip(front.sessions,pre):
                state=s.state()
                for owner,r,c in zip(o.owners,batch.requests,actual.commits,strict=True):
                    if int(state[owner,2])!=r.end or state[owner,6] or int(state[owner,0]) not in (1,3):
                        raise ValueError(f"PP0 uncommitted owner {owner}")
                    if c.token is not None:
                        ptr,capacity=s.allocations[owner]
                        if (capacity<=r.end or s.dev.get(ptr+r.end*4,1,torch.int32).item()!=c.token):
                            raise ValueError(f"PP0 missing returned token {owner}")
        sender=self.workers.submit(verify_pre)
        try:
            if identical:
                back_run.verify_commits(back,post,replace(expected,batch_id=seq),actual)
            else:
                back_run.verify(back,post,parts,ref,replace(expected,batch_id=seq),actual)
        finally:
            sender.result()
        name=case.path.name
        if name=="L1" and b.mode=="prefill":
            name="G5-prefill"
        if j and name in ("D1","C8192","G2"):
            name+="-continuation"
        if decision:
            if any(o.status[4]!=decision["feasible_rows"] for o in pre+post):
                raise ValueError("G4 availability differs across stages")
            name="G4-"+decision["condition"]
        switched=bool(self.rows and self.rows[-1]["graph"]!=b.graph)
        if switched:
            phase="switch"
        rebuilt=b.n if name=="G6-11" and step==2 else 0
        d=sum(r.decode for r in b.requests)
        spans,stamps=timing(self.a,self.z,pre,post,ack)
        row=measure_batch(case.plans[j],spans,batch,scope="joint",version=self.a.version,
                  timebase="monotonic host brackets, 50 MHz device",scenario=name,phase=phase,
                  reference=str(case.path/f"back-{step}.safetensors"),prefill=b.n-d-rebuilt,
                  rebuilt=rebuilt,generated=b.y,first_tokens=sum(r.sample and not r.decode for r in b.requests),
                  feedback=[vars(c) for c in actual.commits],correct=True,
                  next_state=dict(positions=[r.end for r in b.requests],slots=[pre[0].slots,post[0].slots]))
        row.update(bitwise_reference_batch=repeat_of[1] if identical else None,
                   first_graph=b.graph not in self.warm,graph_switch=switched,
                   first_for_case=not any(x["scenario"]==name for x in self.rows),
                   matches_canonical_feedback=cpu==expected,follow=info.get("follow"),
                   front_step=step,forward_bytes=b.n*41040,sample_bytes=4*b.y,
                   clocks=[self.a.clock,self.z.clock],stamps=stamps,
                   banks=[pre[0].status[11],post[0].status[18]])
        for side in ("pp0","pp1"):
            w=row["windows"][side]
            limit=row["plan"][side]["ms"]/0.8
            w.update(limit_ms=limit,timing_ok=w["ms"]<=limit,over_ms=w["ms"]-limit)
        if "prompt" in info:
            row["prompt"]=info["prompt"]
        if decision:
            row["g4"]=decision
        if case.sweep and j==0:
            row["g1"]=dict(tickets=[s.acknowledged for stage in (self.a,self.z) for s in stage.sessions],
                           queues=[s.queue for stage in (self.a,self.z) for s in stage.sessions])
        if case.path.name=="G2":
            r=b.requests[-1]
            row["g2"]=dict(start=r.history,stop=r.end,last=r.last,sampled=r.sample,
                           first_token=actual.commits[-1].token)
        row.update(events or {})
        self.warm.add(b.graph)
        self.rows.append(row)
        print("joint",seq,name,phase,b.n,b.graph,"ms",round(row["ms"],5),
              "limit",round(row["limit_ms"],5),row["status"],"sample",actual.commits[0].token,
              "ordered",True,flush=True)

    def compare_states(self,outputs,*,prime):
        def transfer(i):
            return joint_capture.repeat((self.a,self.z)[i],outputs[i],self.captures[i],i==0,
                                        prime=prime)
        return all(list(self.workers.map(transfer,(0,1))))

    def regular(self,case,end,phase,decision=None,*,prime=False,repeat_of=None):
        path=case.path
        # Independent device groups, immutable input logs. Finish both
        # restores before issuing either calibration or a model command.
        def restore(stage,prefix):
            return back_run.provision(stage,path,case.records[:end],prefix,
                                      prompt_streams=case.streams,decision=decision,
                                      reuse_history=repeat_of is not None and path.name=="L1")
        front=self.workers.submit(restore,self.a,case.front_prefix)
        try:
            streams=restore(self.z,case.prefix)
        finally:
            front.result()
        self.calibrate()
        delivered=Counter()
        for j in range(end):
            b=case.records[j][0]
            params=dict(row_limit=8192 if path.name=="G2" else b.n)
            if decision:
                params.update(row_limit=decision["row_limit"],times=decision["times_ms"])
            outputs=self.ch.step(**params)
            self.check(case,j,outputs,"first" if j else phase,decision=decision,
                       repeat_of=None if j else repeat_of)
            if prime and j==0:
                self.compare_states(outputs,prime=True)
            if path.name=="L1":
                from .context_check import receipt
                last=next(iter(streams.values()))[-1] if b.mode=="prefill" else case.records[j][1].item()
                self.rows[-1]["context"]=[receipt(s.sessions,outputs[0][0].batch,outputs[-1],last)
                                          for s in (self.a,self.z)]
            for c in outputs[-1].commits:
                delivered[c.request_id,c.generation]+=int(c.token is not None)
            if path.name=="D1" and j:
                print("closed D1",self.ch.seq,self.a.version,flush=True)
        if path.name=="G2" and delivered[63,1]!=1:
            raise ValueError("G2 first token count")
        for stage in (self.a,self.z):
            for s in stage.sessions:
                if s.state()[:,15].tolist()!=[delivered[u] for u in s.users]:
                    raise ValueError("wrong delivery count")
            stage.clear_replay(tuple(r for r in b.requests if not r.last and not r.decode),
                               reserved=decision["reserve"] if decision else 0)

    def calibrate(self):
        list(self.workers.map(lambda s:s.calibrate(),(self.a,self.z)))

    def continuous(self,case):
        """Exercise the inference iterator using the original natural prompt.

        Observe each real step before another step can reuse its outputs.
        Only the prompt, never the expected decoded token, is offered.
        """
        from types import SimpleNamespace
        from .generate import generate
        prompt=case.records[0][1]
        limit=len(case.records)
        observed=[]
        def checked_step(**options):
            j=len(observed)
            result=self.ch.step(**options)
            self.check(case,j,result,"first")
            observed.append(self.rows[-1])
            return result
        self.calibrate()
        channel=SimpleNamespace(front=self.a,back=self.z,step=checked_step)
        events=generate(channel,[prompt],limit)
        for j,(event,record) in enumerate(zip(events,case.records,strict=True)):
            batch,_,_,_,feedback,_,_=record
            commit,=feedback.commits
            expected=dict(batch=observed[j]["batch_id"],graph=batch.graph,request=commit.request_id,
                          position=commit.position,token=commit.token,finished=commit.finished or j+1==limit)
            if event!=expected:
                raise ValueError(f"unexpected stream event {event} vs {expected}")
            observed[j]["stream_event"]=event
        for stage in (self.a,self.z):
            for s in stage.sessions:
                if s.state()[:,15].tolist()!=[limit]:
                    raise ValueError("natural stream delivery count")
            stage.clear_replay()

    def pressure(self,case):
        self.calibrate()
        left=Pressure(case.path,case.records)
        right=case.control
        for j,(b,*_) in enumerate(case.records):
            a=left.before(self.a,j)
            z=right.before(self.z,j)
            if a!=z:
                raise ValueError("G6 release epochs differ")
            outputs=self.ch.step(row_limit=b.n,**z)
            # PP0's ACK command reports the committed state, not the RUN.
            committed=[replace(o,batch=sent.batch) for o,sent in zip(outputs[2],outputs[0],strict=True)]
            front_events=left.after(self.a,j,committed,outputs[-1])
            events=right.after(self.z,j,outputs[1],outputs[-1])
            if front_events!=events:
                raise ValueError("G6 page accounting differs across stages")
            self.check(case,j,outputs,"first",events=events)
        left.finish(self.a)
        right.finish(self.z)

    def admission(self,case):
        c=case.control
        left,right=self.captures
        for group in ((0,1,2),(3,4)):
            for buf in left+right:
                buf.used=0
            deferred=[]
            self.calibrate()
            c.before(self.z,group[0])
            for s in self.a.sessions:
                for item in c.queue[len(s.users):c.offered]:
                    s.offer(item.rid,item.tokens,1,item.limit)
            self.ch.launch()
            sent=self.ch.collect(self.a)
            for j in group:
                if j!=group[0]:
                    c.before(self.z,j)
                    self.ch.release_receiver(sent[0].batch.batch_id)
                held=j!=group[-1]
                capture=None
                if held:
                    saved=joint_capture.snapshot(self.a,sent,left,True)
                    self.ch.launch(hold_receiver=True)
                    following=self.ch.collect(self.a)
                    owners=sent[0].owners+following[0].owners
                    if len(owners)!=len(set(owners)) or following[0].status[8]!=2:
                        raise ValueError("two batches shared an owner or lost a publication")
                    if j in (0,3) and len(owners)!=128:
                        raise ValueError("did not admit two groups of 64")
                    if j==0:
                        if self.a.command()[0].action!="blocked":
                            raise ValueError("G3 expected backpressure")
                        for s in self.a.sessions:
                            if s.state()[128:,0].any():
                                raise ValueError("admitted owner 129 too early")
                self.ch.acknowledge()
                ack=self.ch.collect(self.a,"blocked" if held else "drained")
                received,feedback=self.ch.receive(sent)
                events=c.after(self.z,j,received,feedback)
                events["sender_pending"]=sent[0].status[8]
                events["buffered_before_receiver"]=j!=group[0]
                if held:
                    # Reuse the live slots as soon as the device has saved
                    # the published outputs. The comparisons run after drain.
                    joint_capture.committed(saved,left)
                    receiver=joint_capture.snapshot(self.z,received,right,False)
                    joint_capture.committed(receiver,right)
                    capture=(saved,receiver)
                    events["capture_bytes"]=[buf.used for buf in left+right]
                deferred.append((j,(sent,received,ack,feedback),capture,events))
                if held:
                    sent=following
            for j,outputs,capture,events in deferred:
                phase="steady" if j in (1,4) else "first"
                self.check(case,j,outputs,phase,capture=capture,events=events)
        c.finish(self.z)
        completion(self.a,c.delivered)
        self.a.clear_replay()

    def run(self,jobs,full):
        table={c.path.name:c for c in jobs}
        for case in jobs:
            name=case.path.name
            if name=="natural-0":
                self.continuous(case)
                continue
            if name=="G3":
                self.admission(case)
                continue
            if name.startswith("G6-"):
                self.pressure(case)
                continue
            if name=="L1" and case.records[0][0].mode=="prefill":
                for stage in (self.a,self.z):
                    reject_overflow(stage)
            # Reuse the formal D1 continuation as the first full loop.
            # The return from the 8192 graph still has its own measured D1.
            if case.sweep=="visit" and name=="D1":
                case=replace(table["D1"],sweep="visit")
            trials=(4 if full and name[0] in "DMPLC" and case.sweep!="return"
                    and not (name=="L1" and case.records[0][0].mode=="prefill") else 1)
            shared=trials>1 and self.captures is not None
            first=len(self.rows)
            for trial in range(trials):
                end=1 if trial<trials-1 or case.sweep=="return" else len(case.steps)
                self.regular(case,end,"steady" if trial else "first",prime=shared and not trial,
                             repeat_of=(case,first) if shared and trial else None)
        if full:
            times,sources=measured(self.rows,self.a.version,"joint")
            for decision in plans(times,8192):
                name="M"+str(decision["expected"]) if decision["queue_depth"] else "D32"
                self.regular(replace(table[name],sweep=False),1,"first",dict(decision,sources=sources))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/runs/retained82"))
    parser.add_argument("--library",type=Path,default=Path("build/joint/libglm_mega.so"))
    parser.add_argument("--label",required=True)
    parser.add_argument("--cases",nargs="+")
    args=parser.parse_args()
    full=not args.cases
    selected=[x for x in (args.cases or CASES) if x!="G4"]
    version=sha256(args.library.read_bytes()).hexdigest()
    path=args.root/("joint-"+run_name(version,args.label)+".json")
    if path.exists():
        raise FileExistsError(path)
    start=monotonic()
    jobs,replay,ff,bf,weights=prepare(args.root,selected)
    prep=monotonic()-start
    print("prepared",len(jobs),"in",prep,"library",version,flush=True)
    with devices(args.library,joint=True) as ranks,ports(ranks) as mapped, \
            ThreadPoolExecutor(4) as left,ThreadPoolExecutor(4) as right,ThreadPoolExecutor(3) as workers:
        before=monotonic()
        future=workers.submit(Stage,ranks[:4],weights,replay,joint=True)
        z=BackStage(ranks[4:],weights,joint=True)
        a=future.result()
        elapsed=monotonic()-before
        a.workers=a.handoff_workers=left
        z.workers=right
        a.programs[0].handoff_workers=left
        for p in a.programs:
            p.layers_range=range(24)
        ch=Channel(a,z,mapped)
        runner=Pipeline(a,z,ch,workers)
        before=monotonic()
        def cache(stage,family):
            if family is None:
                return []
            def rank(p):
                p.decode_bank=DecodeBank(p,family)
                return p.decode_bank.nbytes
            return list(stage.workers.map(rank,stage.programs))
        banks=list(workers.map(cache,(a,z),(ff,bf)))
        if "G3" in selected:
            runner.captures=list(workers.map(joint_capture.allocate,(a,z)))
        cache_s=monotonic()-before
        print("combined load",elapsed,"banks",banks,cache_s,flush=True)
        error=None
        try:
            list(workers.map(lambda stage:stage.start(),(a,z)))
            runner.run(jobs,full)
        except Exception as exc:
            error=exc
            print("joint failed",repr(error)[:680],flush=True)
        finally:
            for stage in (a,z):
                if all(s.active and s.seq==s.acknowledged for s in stage.sessions):
                    try:
                        stage.stop()
                    except Exception as stop_error:
                        print("drain",repr(stop_error),flush=True)
                        error=error or stop_error
            report=dict(version=version,full=full,complete=error is None,preparation_s=prep,
                        load_s=elapsed,stage_load_s=[a.load,z.load],memory=[a.memory,z.memory],
                        startup_s=[getattr(s,"startup",None) for s in (a,z)],bank_s=cache_s,bank_bytes=banks,
                        labels={k:s.programs[0].graph_labels for k,s in (("pp0",a),("pp1",z))},
                        capture_bytes_per_rank=runner.captures[0][0].size if runner.captures else 0,
                        failure=repr(error) if error else None,reports=runner.rows)
            with path.open("x") as out:
                json.dump(report,out)
            os.chown(path,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
        if error is not None:
            raise error
    print("joint drained",len(runner.rows),"timely",sum(r["timing_ok"] for r in runner.rows),flush=True)


if __name__=="__main__":
    main()
