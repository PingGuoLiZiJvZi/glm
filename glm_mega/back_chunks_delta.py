"""G2 diagnosis on just the decodes with different samples.

Keep the measured 8192-row snapshots immutable. For CPU diagnosis collocate
counterfactual decodes on otherwise unused rows of the first projection
block. Never accept a compact replay if an original row changes.
"""
from dataclasses import replace
from pathlib import Path
import json

import torch

from .back_delta import original_shape
from .back_owner_audit import candidates
from .back_reference import LAYERS, check_binding, commit_state, front_source, handoff
from .protocol import Batch, Boundary, Feedback
from .reference import Trace, run, state_key
from .snapshot import compare, read
from .weights import HEAD, Weights


def prefix(path,b,rows,config):
    cpu={}
    if b.batch_id==63:
        for j in rows:
            r=b.requests[j]
            keys=tuple("state."+state_key(r,i) for i in LAYERS)
            prev,data,meta=read(path/f"{j}.safetensors",include=lambda k:k.startswith(keys))
            old,=prev.requests
            if ((old.request_id,old.generation,old.end)!=(r.request_id,r.generation,r.history)
                    or config!=meta["config"]):
                raise ValueError("wrong G2 decode prefix")
            cpu.update((k[6:],v) for k,v in data.items())
        return cpu,None
    keys=tuple("state."+state_key(b.requests[j],i) for j in rows for i in LAYERS)
    last,data,meta=read(front_source(path)/"63.safetensors",include=lambda k:k.startswith(keys))
    if config!=meta["config"]:
        raise ValueError("inconsistent source for G2 CPU state")
    cpu={k[6:]:v for k,v in data.items()}
    lookup={(r.request_id,r.generation,r.end):i for i,r in enumerate(last.requests)}
    owners={lookup[r.request_id,r.generation,r.history] for r in (b.requests[j] for j in rows)}
    def include(k):
        fields=k.split(".")
        return (k.endswith((".vk",".conv")) or
                len(fields)==4 and fields[0]=="0" and int(fields[-1]) in owners)
    prev,values,info=read(path/"back-63.safetensors",include=include)
    if last!=prev or info["config"]!=config:
        raise ValueError("wrong G2 source for PP1 state")
    ordered={}
    commit_state(last,values,ordered,owners=owners)
    return cpu,ordered


def audit(w,path,step,*,width=128):
    b,parts,info,left=handoff(path,step)
    keys={"control","samples","hidden","logits"}
    prev,back,meta=read(path/f"back-{step}.safetensors",include=keys.__contains__)
    check_binding(b,info,prev,meta)
    right=Feedback.unpack(b,bytes(back["control"]),bytes(back["samples"]))
    if b.n!=8192 or b.row_map!=tuple(range(8192)) or b.sample_rows!=tuple(range(b.y)):
        raise ValueError("unexpected G2 sampling rows")
    raw,old,src=read(front_source(path)/f"{step}.safetensors",include=lambda k:
                     k in keys or k=="input" or k.startswith("shard.") or k.endswith(".gate.ids"))
    if raw!=b or src["config"]!=meta["config"]:
        raise ValueError("different raw source")
    changed=(old["input"]!=parts["input"]).nonzero().flatten().tolist()
    if changed!=info.get("follow",{}).get("changed",[]):
        raise ValueError("feedback and new input disagree")
    rows=[]
    for j,(c,f) in enumerate(zip(left.commits,right.commits,strict=True)):
        if c==f:
            continue
        r=b.requests[j]
        pair=[c.token,f.token]
        x=candidates(w[HEAD],pair,old,j,j)
        y=candidates(w[HEAD],pair,back,j,j)
        if not r.decode or [x["ties"][0],y["ties"][0]]!=pair:
            raise ValueError("expected greedy decode and original tie rule")
        print(json.dumps(dict(step=step,owner=r.request_id,row=j,ids=pair,
                              input=[int(old["input"][j]),int(parts["input"][j])],cpu=x,ordered=y)),flush=True)
        if j not in changed:
            rows.append(j)
    prior,current=prefix(path,b,rows,meta["config"])
    def take(source):
        x=Boundary.unpack([source[f"shard.{r}"] for r in range(4)])
        return Boundary(**{k:v[rows] for k,v in vars(x).items()})
    a,d=take(old),take(parts)
    variants=[("control",a,prior),("boundary",d,prior)]
    if current is not None:
        variants.extend([("state",a,current),("both",d,current)])
    requests=[]
    states={}
    for n,(_,_,state) in enumerate(variants):
        for j in rows:
            r=b.requests[j]
            tmp=replace(r,request_id=r.request_id+(n<<32))
            requests.append(tmp)
            for i in LAYERS:
                key=state_key(r,i)
                fields=("position","kv","pools","tail") if i%4==3 else ("position","vk","conv")
                for field in fields:
                    states[state_key(tmp,i)+field]=state[key+field]
    inputs=Boundary(**{k:torch.cat([getattr(x,k) for _,x,_ in variants]) for k in vars(a)})
    small=Batch(step,tuple(requests))
    positions=rows+[j for j in range(b.y) if j not in rows][:small.n-len(rows)]
    # The vocab still uses all original sample rows. Other projections use
    # only leading blocks. Check the controls as soon as each route is ready.
    def observe(i,k,x):
        if k=="gate.ids":
            compare(step,i,"control.route",old[f"trace.{i}.gate.ids"][rows],x[:len(rows)])
    mode=original_shape(b,positions,positions,meta["config"])
    if not b.y<=width<=b.n:
        raise ValueError("insufficient CPU diagnostic width")
    mode.n=width
    print("G2",step,"owners",[b.requests[j].request_id for j in rows],"CPU projection",width,"Y",b.y,flush=True)
    with mode:
        (h,logits,out),_=run(w,small,inputs,states,Trace(observe=observe),24,45)
    compare(step,44,"control.hidden",old["hidden"][rows],h[:len(rows)])
    compare(step,44,"control.logits",old["logits"][rows],logits[:len(rows)])
    if out.commits[:len(rows)]!=tuple(left.commits[j] for j in rows):
        raise ValueError("frozen G2 control could not be reproduced")
    for n,(name,_,_) in enumerate(variants):
        print(name,[c.token for c in out.commits[n*len(rows):(n+1)*len(rows)]],flush=True)
    print("ordered",[right.commits[j].token for j in rows],flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/runs/retained82"))
    parser.add_argument("--width",type=int,default=128)
    parser.add_argument("steps",type=int,nargs="+",choices=[63,64])
    args=parser.parse_args()
    w=Weights()
    with torch.inference_mode():
        for i in args.steps:
            audit(w,args.root/"G2",i,width=args.width)
