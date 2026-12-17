"""Bind the frozen PP0 and PP1 references for one two-stage run."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

from .back_control import graph_sweep
from .back_run import prepare_cases
from .budget import _wire, old_positions, reference_budget
from .replay_inputs import ReplayInputs
from .snapshot import read, compare, fingerprint
from .weights import Weights


def pair_plan(a,b):
    if any(a[k]!=b[k] for k in ("req","n","y")):
        raise ValueError("stage budget inputs differ")
    total={k:a[k] for k in ("req","n","y")}
    total.update(pp0=a["pp0"],pp1=b["pp1"])
    for k in ("load","old"):
        total[k]={str(l):v for stage in (a,b) for l,v in stage[k].items()}
    wire=_wire(a["n"],a["y"])
    x,y=a["pp0"]["ms"],b["pp1"]["ms"]
    total.update(wire_ms=wire,batch_ms=x+y+wire,batch_limit_ms=(x+y+wire)/0.8,cycle_ms=max(x,y,wire))
    if a.get("example") and a.get("example")==b.get("example"):
        d0,d1=a["delta_example_ms"]["pp0"],b["delta_example_ms"]["pp1"]
        total.update(example=a["example"],delta_example_ms=dict(pp0=d0,pp1=d1,batch=d0+d1,
                     wire=0,cycle=total["cycle_ms"]-max(x-d0,y-d1,wire)))
    return total


def continuation(path,step,original,record):
    b,ids,shards,_,_,meta,_=record
    _,old,info=original
    actual,patch,tag=read(path/f"joint-{step}.safetensors")
    if (b!=actual or tag["input"]!=fingerprint(ids) or tag["source"]!=info["source"]
            or tag["source_step"]!=meta["follow"]["source_step"]
            or tag["front"]!=meta["front"] or tag["shards"]!=[part[2] for part in meta["shards"]]):
        raise ValueError("invalid changed-input reference")
    n,count=tag["rows"],tag["owners"]
    if n!=sum(r.length for r in b.requests[:count]):
        raise ValueError("partial reference cuts an owner")
    ref=dict(old,input=ids)
    ref.update({f"shard.{i}":value for i,value in enumerate(shards)})
    for key,x in patch.items():
        parts=key.split(".")
        if len(parts)==4:
            for rank in range(4):
                ref[str(rank)+key[1:]]=x
        else:
            prefix=count if len(parts)==3 else n
            if len(x)!=prefix:
                raise ValueError(f"invalid row count for {key}")
            ref[key]=x if len(old[key])==prefix else torch.cat((x,old[key][prefix:]))
    # Old positions are a sum over owners. The long G2 prompt is unchanged.
    req=[(r.history,r.length) for r in b.requests]
    pools={}
    for l in range(3,24,4):
        key=f"{l}.selected"
        pools[l]=(info["budget"]["old"][str(l)]-old_positions(req[:count],old[key][:n])
                  +old_positions(req[:count],ref[key][:n]))
    routes={l:ref[f"{l}.ids"] for l in range(3,24)}
    plan=reference_budget(req,b.y,routes,pools,stage=0)
    return b,ref,dict(info,budget=plan)


@dataclass
class Case:
    path: Path
    steps: tuple
    records: list
    prefix: object
    control: object
    sweep: object
    streams: object
    sender: list
    plans: list
    front_prefix: object


def prepare(root,names,steady=True):
    args=SimpleNamespace(root=root/"finish",cases=names,isolate=False,shared_decode=True,steady=steady)
    cases=list(dict.fromkeys(x for k in names for x in (graph_sweep() if k=="G1" else [k])))

    def receiver():
        return prepare_cases(args,45)
    # The two readers consume disjoint layer ranges from the same files.
    with ThreadPoolExecutor(max_workers=7) as readers:
        job=readers.submit(receiver)
        replay=ReplayInputs(root,cases,readers=readers)
        back,family,_,weights=job.result()
    front_family=None
    if (root/"D64",64) in replay.seeds:
        state,history=replay.seeds[root/"D64",64]
        front_family=SimpleNamespace(prefix=(state,history,None),
                                    requests=replay.records[root/"D64",64][0][0].requests)
    from .joint_prompt import CASES as changed
    from .prompt_merge import merge_prompt
    jobs=[]
    for path,steps,records,prefix,decision,control,sweep,streams in back:
        folder=root/path.name
        sender=[]
        records=list(records)
        plans=[]
        for step,record in zip(steps,records,strict=True):
            if path.name.startswith("G6-"):
                ref=replay.g6.sources[control.pages][step][2]
            else:
                ref=replay.records[folder,step][1]
            if "follow" in record[5]:
                ref=continuation(path,step,ref,record)
            if ref[0]!=record[0]:
                raise ValueError(f"unmatched batch {path}/{step}")
            compare(step,0,"stage inputs",ref[1]["input"],record[1])
            plan=pair_plan(ref[2]["budget"],record[5]["budget"])
            if (path.name,step) in changed:
                ref,records[len(plans)],plan=merge_prompt(root,path.name,step,ref,record,plan)
            plans.append(plan)
            sender.append(ref)
        initial=None
        if prefix is not None:
            state,history=replay.seeds[folder,steps[0]]
            if front_family is not None and prefix is family.prefix:
                # Prefix sharing was checked by DecodeFamily via actual
                # inode, request IDs, positions, generation and token log.
                initial=front_family.prefix
            else:
                initial=(state,history,None)
        jobs.append(Case(path,steps,records,prefix,control,sweep,streams,sender,plans,initial))
    return jobs,replay,front_family,family,weights or Weights()
