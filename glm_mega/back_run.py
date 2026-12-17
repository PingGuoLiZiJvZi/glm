"""Independent PP1 replay. All reference reads and restores precede publication."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from time import monotonic, time

import torch

from .back import BackStage, FIELDS, PART
from .back_reference import check_binding, field_views, handoff, initial
from .prefix import seed
from .protocol import Boundary, Feedback
from .replay_inputs import case_steps
from .runtime import devices
from .snapshot import compare, read
from .verify_front import verify_state, _checker
from .weights import Weights


def load(path,step,stop,*,shared=None):
    batch,parts,info,cpu=handoff(path,step)
    file=path/f"back-{step}.safetensors"
    b,ref,meta=read(file)
    if "decode_parent" in meta:
        if stop!=45:
            raise ValueError("projected decode requires a complete PP1")
        from .back_decode import DecodeFamily
        return DecodeFamily(path.parent,load).project(path,step)
    shards=[parts[f"shard.{i}"] for i in range(4)]
    check_binding(batch,info,b,meta)
    from .continued_attention import eligible
    from .kda_order import short_continuation
    if short_continuation(batch) and meta.get("kda_continuation")!=batch.n//16*16:
        raise ValueError(f"{path}/{step} requires the blocked KDA continuation snapshot")
    if eligible(batch) and meta.get("attention_order")!="selected-2064":
        raise ValueError(f"{path}/{step} needs the selected-2064 continuation snapshot")
    if "preset_prefix" in meta:
        from .back_reference import LAYERS
        from .reference import state_key
        prefix=initial(path,step,b,meta["config"])
        if prefix[2]!=meta["preset_prefix"]:
            raise ValueError("long reference and preset differ")
        if shared is not None:
            shared[path,step]=prefix
        for layer in LAYERS:
            if layer%4!=3:
                continue
            for j,r in enumerate(b.requests):
                for field in ("kv","pools"):
                    key=f"0.{layer}.{field}.{j}"
                    before=prefix[0][state_key(r,layer)+field]
                    ref[key]=torch.cat((before,ref[key]))
    if "mixed_parent" in meta:
        from .back_record import reference_digest
        if path.name=="M8192" or step!=32 or stop!=45:
            raise ValueError("invalid mixed reference dependency")
        parent=path.parent/"M8192"
        if shared is None:
            shared={}
        if "large" not in shared:
            shared["large"]=load(parent,32,45)
            shared["digest"]=reference_digest(parent/"back-32.safetensors")
        full,ids,base_shards,state,_,config,_=shared["large"]
        if (shared["digest"]!=meta["mixed_parent"] or config["config"]!=meta["config"] or
                b.requests[:-1]!=full.requests[:32] or b.requests[-1].history or
                replace(b.requests[-1],length=full.requests[-1].length)!=full.requests[-1]):
            raise ValueError("mixed prefix belongs to another batch")
        compare(step,23,"mixed input",ids[:b.n],parts["input"])
        parent_data=Boundary.unpack(base_shards)
        for k,v in vars(Boundary.unpack(shards)).items():
            compare(step,23,k,getattr(parent_data,k)[:b.n],v)
        for k,v in state.items():
            if k.endswith((".conv",".vk")):
                ref[k]=torch.cat((v[:32],ref[k]))
            elif len(k.split("."))==4 and int(k.rsplit(".",1)[1])<32:
                ref[k]=v
    for k in tuple(ref):
        fields=k.split(".")
        if len(fields)==4 and fields[0]=="0" and fields[2] in ("kv","pools"):
            for rank in range(1,4):
                ref[f"{rank}."+k[2:]]=ref[k]
    prefix="" if stop==45 else "isolate."
    for field in ("hidden","logits","control","samples"):
        ref[field]=ref[prefix+field]
    ack=Feedback.unpack(b,bytes(ref["control"].tolist()),bytes(ref["samples"].tolist()))
    return b,parts["input"],shards,ref,ack,meta,cpu


def verify(stage,outcomes,shards,ref,expected,actual,*,deliveries=None):
    b=outcomes[0].batch
    # Each field was split after flattening. A quarter can end mid-row.
    pieces=[dict(field_views(s,b.n)) for s in shards]
    check=_checker(stage.ranks[0].library)
    def verify_rank(p):
        for ptr,(name,width,dtype) in zip(p.inputs,FIELDS,strict=True):
            value=p.dev.get(ptr,(b.n,width),dtype)
            for index,part in enumerate(value.view(4,-1)):
                check(b.batch_id,23,f"{p.r}.{name}.shard{index}",pieces[index][name],part)
        verify_state([p],b,outcomes[0].slots,ref,p.layers_range,check)
        h=p.dev.get(p.hidden,(b.n,4096))
        check(b.batch_id,44,f"{p.r}.hidden",ref["hidden"],h)
        if b.y:
            logits=p.dev.get(p.logits,(b.y,PART))
            check(b.batch_id,44,f"{p.r}.logits",ref["logits"].chunk(4,1)[p.r].contiguous(),logits)
    list(stage.workers.map(verify_rank,stage.programs))
    verify_commits(stage,outcomes,expected,actual,deliveries=deliveries)


def verify_commits(stage,outcomes,expected,actual,*,deliveries=None):
    b=outcomes[0].batch
    if expected!=actual:
        raise ValueError(f"feedback {actual} differs from {expected}")
    for s,o in zip(stage.sessions,outcomes,strict=True):
        owners=s.state()
        if deliveries is not None:
            counts=[deliveries[user] for user in s.users]
            if owners[:,15].tolist()!=counts:
                raise ValueError(f"rank={s.dev.rank} duplicate or missing G2 token delivery")
        for idx,r,c in zip(o.owners,b.requests,actual.commits,strict=True):
            record=owners[idx]
            if (int(record[2])!=r.end or int(record[6]) or record[0] not in (1,3)
                    or c.finished and int(record[0])!=3):
                raise ValueError(f"rank={s.dev.rank} position or completion was not committed")
            if c.token is not None:
                addr,length=s.allocations[idx]
                if length<=r.end or s.dev.get(addr+r.end*4,1,torch.int32).item()!=c.token:
                    raise ValueError("sample not committed to token log")


def prepare_chunks(path,steps,jobs,loaded,*,family=None):
    """Overlap CPU mapping and disjoint reads, all before device creation."""
    def prefix():
        b,_,info=read(path/"back-63.safetensors",include=lambda key:False)
        return initial(path,63,b,info["config"])
    with ThreadPoolExecutor(max_workers=4) as pool:
        state=None if family and len(family.requests)>=63 else pool.submit(prefix)
        pending={("G2",steps):[pool.submit(load,path,i,45) for i in steps]}
        # Use the same readers for the independent cases once a G2 read
        # finishes. No second weight mapping or second pool is needed.
        for case,_,_ in jobs:
            if case.startswith(("P","G1-M")):
                cuts=case_steps(path.parent,case)
                if (case,cuts) not in pending:
                    pending[case,cuts]=[pool.submit(load,path.parent/case,i,45) for i in cuts]
        weights=Weights()
        for key,records in pending.items():
            loaded[key]=[f.result() for f in records]
        if state is not None:
            return state.result(),weights
        batch,_,_,_,_,meta,_=loaded["G2",steps][0]
        return family.check_prefix(path,batch,meta),weights


def mixed_prefix(path,record,source,base,prefix):
    """Share the G2 initial snapshot only across the same leading owners."""
    b,ids,_,_,_,meta,_=record
    parent,tokens,_,_,_,info,_=base
    n=sum(r.decode for r in b.requests)
    if (n and b.requests[:n]==parent.requests[:n] and all(r.decode for r in b.requests[:n])
            and all(not r.history for r in b.requests[n:])
            and b.row_map==tuple(range(b.n)) and parent.row_map==tuple(range(parent.n))
            and meta["config"]==info["config"] and torch.equal(ids[:n],tokens[:n])
            and all((path/f"{i}.safetensors").samefile(source/f"{i}.safetensors")
                    for i in range(n))):
        return prefix
    return initial(path,b.batch_id,b,meta["config"])


def provision(stage,path,records,prefix,*,intermediate=False,decision=None,control=None,prompt_streams=None,reuse_history=False):
    """Initialize an empty stage from a frozen request log and its own layer state."""
    streams={}
    b,ids,_,_,_,meta,_=records[0]
    from collections import Counter
    samples=Counter((r.request_id,r.generation) for batch,*_ in records for r in batch.requests if r.sample)
    limit=max(1,max(samples.values(),default=0))
    resumed=path.name=="L1" and b.mode=="prefill"
    if not control and any(r.history for r in b.requests):
        state,history,_=prefix
        streams=prompt_streams or {}
        if path.name=="G2":
            from .g2_inputs import max_tokens
            limit=max_tokens()
        elif path.name.startswith("G1-M"):
            from .g1_inputs import prefill_tokens
            streams=prefill_tokens(path.parent,path.name)
        elif any(not r.decode for r in b.requests):
            from .inputs import load,sequences
            corpus,cases=load(path.parent/"inputs.json")
            streams={(r.request_id,r.generation):seq for r,seq in
                     zip(b.requests,sequences(corpus,cases[path.name]),strict=True) if not r.decode}
        def prepare_rank(p):
            bank=getattr(p,"decode_bank",None)
            seed(p,b,state,history,ids,limit,prefill_tokens=streams,
                 prompt_lengths={k:len(v) for k,v in streams.items()},
                 bank=bank if bank and state is bank.state else None,reuse_history=reuse_history)
        list(stage.workers.map(prepare_rank,stage.programs))
    elif not control:
        offset=0
        for r in b.requests:
            prompt=ids[offset:offset+r.length]
            if intermediate:
                prompt=torch.cat((prompt,prompt[:1]))
            elif path.name=="C8192" and not r.last:
                from .inputs import load,sequences
                corpus,cases=load(path.parent/"inputs.json")
                seq,=sequences(corpus,cases[path.name])
                prompt=torch.tensor(seq,dtype=ids.dtype)
                compare(b.batch_id,23,"C8192 prompt",ids,prompt[:r.length])
                if len(prompt)!=8193:
                    raise ValueError("missing last C8192 prompt row")
                if len(records)>1:
                    compare(b.batch_id,23,"C8192 continuation",records[1][1],prompt[r.length:])
            elif not r.last:
                if len(b.requests)!=1 or len(records)<2:
                    raise ValueError("missing complete prompt")
                prompt=torch.cat([rec[1] for rec in records])
            for s in stage.sessions:
                s.offer(r.request_id,prompt,r.generation,limit)
            offset+=r.length
    if decision:
        from .g4_replay import reserve_pages
        reserve_pages(stage.sessions,decision["reserve"])
    return streams


def run_case(stage,path,steps,records,prefix,*,phase="first",intermediate=False,decision=None,control=None,
             prompt_streams=None,sweep=False):
    from collections import Counter
    b,ids,_,_,_,meta,_=records[0]
    resumed=path.name=="L1" and b.mode=="prefill"
    streams=provision(stage,path,records,prefix,intermediate=intermediate,decision=decision,
                      control=control,prompt_streams=prompt_streams)
    prev=None
    deliveries=Counter() if path.name=="G2" else None
    for step,(b,ids,shards,ref,ack,meta,cpu) in zip(steps,records,strict=True):
        if intermediate:
            b=replace(b,requests=tuple(replace(r,last=False) for r in b.requests))
            ack=Feedback.from_samples(b,[])
        if prev and not control:
            previous={(c.request_id,c.generation,c.position):c for c in prev.commits}
            offset=0
            for r in b.requests:
                if r.history:
                    c=previous[r.request_id,r.generation,r.history]
                    token=int(ids[b.row_map.index(offset)]) if r.decode else None
                    if c.finished or c.token!=token:
                        raise ValueError("PP0 next input differs from committed PP1 feedback")
                offset+=r.length
        params=control.before(stage,step) if control else {}
        if path.name=="G2":
            # Feed the entire remaining prompt to the scheduler. The next
            # chunk depends on completed decodes, including the short tail.
            params.update(row_limit=8192)
        if decision:
            params.update(row_limit=decision["row_limit"],times=decision["times_ms"])
        outcomes,actual=stage.receive(b,shards,**params)
        if decision and any(o.status[4]!=decision["feasible_rows"] for o in outcomes):
            raise ValueError("G4 PP1 feasible rows differ from sender capacity")
        expected=replace(ack,batch_id=outcomes[0].batch.batch_id)
        if deliveries is not None:
            deliveries.update((r.request_id,r.generation) for r in b.requests if r.sample)
        verify(stage,outcomes,shards,ref,expected,actual,deliveries=deliveries)
        if stage.depth==21:
            scenario=path.name if step==steps[0] or path.name=="natural-0" else path.name+"-continuation"
            if resumed: scenario="G5-prefill"
            if control: scenario=path.name
            if decision: scenario="G4-"+decision["condition"]
            if step!=steps[0]: phase="first"
            if any(r["graph"]==b.graph for r in stage.reports):
                if stage.reports[-1]["graph"]!=b.graph: phase="switch"
            else: phase="first"
            mismatch=None
            if ack!=cpu:
                mismatch=[dict(owner=c.request_id,cpu=c.token,ordered=d.token) for c,d in
                          zip(cpu.commits,ack.commits,strict=True) if c!=d]
            failure=dict(input=meta["follow"],feedback=mismatch) if "follow" in meta else mismatch
            stage.record(outcomes,meta["budget"],scenario,phase,str(path/f"back-{step}.safetensors"),
                         failure=failure,ack=actual,
                         rebuilt=b.n if path.name=="G6-11" and step==2 else 0)
            if sweep and step==steps[0]:
                stage.reports[-1]["g1"]=dict(
                    queues=[s.queue for s in stage.sessions],
                    tickets=[s.acknowledged for s in stage.sessions])
            if "follow" in meta:
                stage.reports[-1]["follow"]=meta["follow"]
                stage.reports[-1]["canonical_input_changed"]=True
            if control:
                stage.reports[-1].update(control.after(stage,step,outcomes,actual))
            if path.name=="G2":
                prompt=b.requests[-1]
                stage.reports[-1]["g2"]=dict(step=step,start=prompt.history,
                        stop=prompt.end,last=prompt.last,sampled=actual.commits[-1].token is not None,
                        delivered=deliveries[prompt.request_id,prompt.generation])
            if decision:
                stage.reports[-1]["g4"]=dict(decision,actual=outcomes[0].batch.graph)
            stage.reports[-1]["matches_canonical_feedback"]=cpu==ack
            stage.reports[-1]["matches_ordered_reference"]=True
            if path.name=="L1":
                from .context_check import receipt
                last=next(iter(streams.values()))[-1] if resumed else ids.item()
                stage.reports[-1]["context"]=receipt(stage.sessions,outcomes[0].batch,actual,last)
            if mismatch:
                print("unresolved canonical disagreement",mismatch,flush=True)
        print("commit",path.name,step,"rows",b.n,"graph",b.graph,"samples",b.y,
              "first_id",actual.commits[0].token,flush=True)
        prev=actual
    if control:
        control.finish(stage)
        return
    if stage.command(kind=2)[0].action!="drained":
        raise ValueError("PP1 commits remain pending")
    stage.clear_replay(tuple(r for r in b.requests if not r.last and not r.decode),
                       reserved=decision["reserve"] if decision else 0)


def prepare_cases(args,stop):
    from .back_control import Admission,Pressure,compare_rebuilt,decisions,graph_sweep
    cases=[]
    family=None
    if "G1" in args.cases and args.isolate:
        raise ValueError("G1 requires one full resident graph sweep")
    if args.isolate and "G2" in args.cases:
        raise ValueError("G2 needs the full 8192-row graph and all three chunks")
    if args.shared_decode or "G1" in args.cases:
        from .back_decode import DecodeFamily
        if args.isolate:
            raise ValueError("shared reference requires all PP1 layers")
        short={"D1","D2","G1-D3","D4","L1","L4","G2","G6","natural-0"}
        family=DecodeFamily(args.root,load,prefix_rows=4 if set(args.cases)<=short else 64)
    from .g6_inputs import STEPS as pressure_steps
    jobs=[]
    for name in args.cases:
        if name=="G1":
            # Keep the 8192 -> D1 switch adjacent. With --steady the
            # exact buckets double as main cases. Consume D1's second
            # token only after recording the final switch.
            sweep=graph_sweep()
            jobs.extend((case,None,"visit") for case in sweep[:-1])
            jobs.append((sweep[-1],None,"return"))
        elif name=="G4":
            jobs.extend((case,decision,False) for case,decision in decisions(args.root))
        elif name=="G6":
            jobs.extend([("G6-14",None,False),("G6-11",None,False)])
        else:
            jobs.append((name,None,False))
    loaded={}
    shared={}
    chunks="G2" in args.cases and not args.isolate
    w=None
    if chunks:
        source=args.root/"G2"
        cuts=case_steps(args.root,"G2")
        prefix,w=prepare_chunks(source,cuts,jobs,loaded,family=family)
        group=loaded["G2",cuts]
        shared[source,cuts[0]]=prefix
    for case,decision,sweep in jobs:
        path=args.root/("L1" if case=="G5" else case)
        steps=(pressure_steps[int(case[3:])] if case in ("G6-11","G6-14")
               else case_steps(args.root,case))
        if args.isolate or (sweep and not (args.steady and sweep=="return")):
            steps=steps[:1]
        if (case,steps) in loaded:
            records=loaded[case,steps]
        elif family and case.startswith(("D","G1-D")) and case!="D1":
            records=[family.project(path,steps[0])]
        elif case=="M8192" and "large" in shared:
            records=[shared["large"]]
        elif case=="G3":
            # Five independent snapshots contain ~21 GiB of owner state.
            # Keep the model offline and preserve the order of the results.
            with ThreadPoolExecutor(max_workers=4) as readers:
                records=list(readers.map(lambda k:load(path,k,stop),steps))
        else:
            records=[load(path,k,stop,shared=shared) for k in steps]
            if case=="M8192" and stop==45:
                from .back_record import reference_digest
                shared.update(large=records[0],digest=reference_digest(path/"back-32.safetensors"))
        loaded[case,steps]=records
        b,_,_,_,_,meta,_=records[0]
        prefix=None
        if (path,steps[0]) in shared:
            prefix=shared[path,steps[0]]
        elif chunks and case.startswith("G1-M"):
            prefix=mixed_prefix(path,records[0],source,group[0],shared[source,cuts[0]])
        elif any(r.history for r in b.requests):
            prefix=(family.check_prefix(path,b,meta) if family and case.startswith(("D","M","G1-","G2")) else
                    initial(path,steps[0],b,meta["config"]))
        control=None
        prompt_streams=None
        if case=="G2":
            from .g2_inputs import replay_prompt
            prompt_streams=replay_prompt(path,records)
        if case=="G3":
            control=Admission(path,records)
        if case.startswith("G6-"):
            control=Pressure(path,records)
            if case=="G6-11":
                compare_rebuilt(loaded["G6-14",pressure_steps[14]],records)
        cases.append((path,steps,records,prefix,decision,control,sweep,prompt_streams))
    return cases,family,chunks,w


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/runs/retained82"))
    parser.add_argument("--library",type=Path,default=Path("build/back/libglm_mega.so"))
    parser.add_argument("--isolate",action="store_true")
    parser.add_argument("--cases",nargs="+",default=["natural-0"])
    parser.add_argument("--label",required=True)
    parser.add_argument("--steady",action="store_true")
    parser.add_argument("--shared-decode",action="store_true")
    parser.add_argument("--deadline",type=float,default=float("inf"))
    args=parser.parse_args()
    stop=28 if args.isolate else 45
    version=sha256(args.library.read_bytes()).hexdigest()[:8]
    dst=args.root/f"pp1-{version}-{args.label}.json"
    if dst.exists(): raise FileExistsError(dst)
    start=monotonic()
    from .back_decode import DecodeBank
    cases,family,chunks,w=prepare_cases(args,stop)
    print("frozen",len(cases),"cases in",round(monotonic()-start,2),"s",flush=True)
    if w is None:
        w=Weights()
    prep=monotonic()-start
    config=dict(size=128,slots=2,pages=64) if args.isolate else {}
    reserve=115 if len(cases)<=16 else 145
    chunks_only=chunks and len(cases)==1
    if chunks_only:
        # One short sweep without a bank. Warm load 29-33 s, then
        # startup, three commits, independent comparisons and drain.
        reserve=62
    if time()+reserve>args.deadline:
        raise TimeoutError("insufficient time for PP1 load and drain")
    with devices(args.library) as ranks, ThreadPoolExecutor(max_workers=4) as pool:
        stage=BackStage(ranks,w,stop=stop,**config)
        stage.workers=pool
        bank_start=monotonic()
        bank_bytes=[]
        if family:
            def preload(p):
                p.decode_bank=DecodeBank(p,family)
                return p.decode_bank.nbytes
            bank_bytes=list(pool.map(preload,stage.programs))
        bank_s=monotonic()-bank_start
        print("snapshot bank",bank_bytes,"bytes per rank",round(bank_s,3),"s",flush=True)
        if time()+(26 if chunks_only else 35)>args.deadline:
            raise TimeoutError("insufficient time to start PP1")
        stage.start()
        complete=True
        error=None
        try:
            for path,steps,records,prefix,decision,control,sweep,prompt_streams in cases:
                if args.isolate and path.name=="natural-0":
                    run_case(stage,path,steps,records,prefix,intermediate=True)
                # Keep CPU disagreements as explicit failures even when we
                # collect all three timings against the same ordered snapshot.
                trials=4 if args.steady and path.name.startswith(("D","M","P","L","C")) else 1
                if sweep=="return" or decision or (path.name=="L1" and records[0][0].mode=="prefill"):
                    trials=1
                for trial in range(trials):
                    if time()+(20 if chunks_only else 30)>args.deadline:
                        complete=False
                        break
                    if stage.steps: stage.calibrate()
                    end=1 if path.name in ("D1","C8192") and trial<trials-1 else len(steps)
                    run_case(stage,path,steps[:end],records[:end],prefix,phase="steady" if trial else "first",
                             decision=decision,control=control,prompt_streams=prompt_streams,sweep=bool(sweep))
                if not complete: break
        except Exception as exc:
            complete=False
            error=exc
        finally:
            if all(s.active and s.seq==s.acknowledged for s in stage.sessions):
                stage.stop()
        report=dict(version=stage.version,stop=stop,load_s=stage.load,replay_s=prep,
                    bank_s=bank_s,bank_bytes=bank_bytes,complete=complete,
                    failure=str(error) if error else None,
                    startup_s=stage.startup,memory=stage.memory,reports=stage.reports)
        with dst.open("x") as f:
            json.dump(report,f,indent=2)
        os.chown(dst,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
    print("controlled exit",stage.steps,flush=True)
    if error is not None:
        raise error
    if not complete:
        raise SystemExit(3)
    if any(not r["correct"] for r in report["reports"]):
        raise SystemExit(2)


if __name__=="__main__":
    main()
