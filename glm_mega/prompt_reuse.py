"""Derive P4096 or the two C8192 steps without recomputing a shared prefix.

For C8192 the CPU command emits both 0 and 1. Once the P8192 ordered
snapshot exists, --ordered-only derives ordered-0. Continue with
glm_mega.front_reference /runs/C8192 1 --resume-ordered.
"""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from .budget import reference_budget
from .inputs import load, sequences
from .int_mm import DotProduct
from .oracle import step, subdict, version
from .protocol import Batch, Feedback, Request
from .reference import EOS, project, state_key
from .snapshot import compare, describe, read, write
from .weights import Weights


def derive(root, case, weights, *, ordered_only=False):
    if ordered_only and case!="C8192":
        raise ValueError("--ordered-only is for C8192")
    source = {"P4096":"D1", "C8192":"P8192"}[case]
    file = "ordered-0.safetensors" if ordered_only else "0.safetensors"
    dest = root/case/file
    tail = root/case/"1.safetensors" if case=="C8192" and not ordered_only else None
    for path in (dest, tail):
        if path is not None and path.exists():
            raise FileExistsError(path)
    inp = root/"inputs.json"
    prompts, cases = load(inp)
    row, = cases[case]
    stream, = sequences(prompts, [row])
    n = int(case[1:])
    req = Request(row["request_id"],row["generation"],0,n,False,case=="P4096")
    if (row["cuts"]!=[n] or row["history"] or row["length"]!=n or row["decode"]
            or row["last"]!=req.last or len(stream)!=n+int(not req.last)):
        raise ValueError("wrong frozen prompt or cut")
    batch = Batch(0, (req,))
    old, data, meta = read(root/source/file)
    config = version(weights, inp)
    config.update(integer_backend="sdot",
                  integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    if (meta["source" if ordered_only else "config"] != config or
            replace(batch, requests=(replace(req,last=not req.last),)) != old):
        raise ValueError("expected identical fresh prompt except for final sampling")
    compare(0, "prompt", "ids", torch.tensor(stream[:n],dtype=torch.int32), data["input"])
    events=meta["events"]
    if not ordered_only and describe(data["hidden"])!=events["44.hidden"]:
        raise ValueError("source final hidden states differ from trace")

    # Neither attention nor FFN consumes the last bit. Check source route
    # identities against the saved manifest before calculating a new budget.
    routes={}
    stop = 24 if ordered_only else 45
    for i in range(3,stop):
        key=f"{i}.ids" if ordered_only else f"{i}.gate.ids"
        value=data[key if ordered_only else "trace."+key]
        actual=describe(value)
        keys=[f"{rank}.{key}" for rank in range(4)] if ordered_only else [key]
        if any(actual!=events[k] for k in keys):
            raise ValueError(f"route mismatch {i}")
        routes[i]=value
    old_positions={i:0 for i in range(3,stop,4)}
    budget=reference_budget([(0,batch.n)],batch.y,routes,old_positions,
                            stage=0 if ordered_only else None)
    if (budget["pp0"]!=meta["budget"]["pp0"] or
            any(meta["budget"]["old"].values())):
        raise ValueError("source is not the same PP0 workload")
    if ordered_only:
        # No PP0 operator consumes the last-chunk bit. Keep the exact ordered
        # events and their source revision. Only the descriptor and Y change.
        write(dest,batch,data,**dict(meta,budget=budget,reused_from=f"{source}/{file}"))
        print(dest,batch.n,batch.y,budget["pp0"]["limit_ms"])
        return
    if batch.y:
        rows=data["hidden"][list(batch.sample_rows)]
        logits=torch.cat([project(rows,w) for w in weights["lm_head.weight"].chunk(4)],1).float()
        ids=logits.argmax(1).tolist()
    else:
        logits=torch.empty(0,154880)
        ids=[]
    feedback=Feedback.from_samples(batch,ids,[req.request_id] if ids and ids[0] in EOS else [])
    control, samples=feedback.pack()
    if Feedback.unpack(batch,control,samples)!=feedback:
        raise ValueError("feedback round trip")
    data.update(logits=logits,control=torch.tensor(list(control),dtype=torch.uint8),
                samples=torch.tensor(list(samples),dtype=torch.uint8))
    events["44.logits"]=describe(logits)
    dest.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        start=Path(tmp)/dest.name
        write(start,batch,data,config=config,budget=budget,events=events,feedback=asdict(feedback),
              reused_through_hidden=f"{source}/0.safetensors")
        if tail is not None:
            # Keep the 45-layer state already verified above. The remaining
            # token belongs to the prompt, independent of P8192's sample.
            state=subdict(data,"state.")
            for i in range(45):
                if state[state_key(req,i)+"position"].item()!=n:
                    raise ValueError(f"bad committed position at layer {i}")
            last=replace(req,history=n,offset=n,length=1,last=True)
            token=torch.tensor(stream[n:],dtype=torch.int32)
            with DotProduct() as backend:
                step(weights,Batch(1,(last,)),token,state,Path(tmp)/tail.name,config)
                if not backend.calls:
                    raise RuntimeError("CPU continuation did not use SDOT")
        dest.hardlink_to(start)
        if tail is not None:
            tail.hardlink_to(Path(tmp)/tail.name)
    print(dest,batch.n,batch.y,ids,budget["pp0"]["limit_ms"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("case",choices=("P4096","C8192"))
    p.add_argument("--ordered-only",action="store_true")
    p.add_argument("--root",type=Path,default=Path("/runs"))
    args=p.parse_args()
    torch.manual_seed(5300)
    derive(args.root,args.case,Weights(),ordered_only=args.ordered_only)
