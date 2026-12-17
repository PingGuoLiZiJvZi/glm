"""Separate changes of CPU batch shape from changes in ordered mixed decoding."""

import argparse
import json
from pathlib import Path

import torch

from .back_owner_audit import candidates, tensors
from .back_record import reference_digest
from .protocol import Boundary, Feedback
from .reference import pre_mix
from .snapshot import describe, read
from .stage_record import _metadata


def leading(path, weights):
    name,digest,embedding,head,params=weights
    src=path/"cab1f8b5-checked"
    fields={"input","hidden","logits","control","samples","trace.24.gate.ids"}
    b,cpu,c=read(src/"32.safetensors",include=lambda k:k in fields or k.startswith("shard."))
    other,back,meta=read(path/"back-32.safetensors",
                         include=lambda k:k in fields or k=="24.ids")
    ordered=_metadata(src/"ordered-32.safetensors")
    if (other!=b or c["config"]!=meta["config"] or ordered["source"]!=c["config"] or
            c["config"][name]!=digest or torch.get_num_threads()!=c["config"]["threads"]
            or b.sample_rows[:32]!=tuple(range(32)) or b.row_map!=tuple(range(b.n))
            or not all(r.decode and r.length==1 for r in b.requests[:32])):
        raise ValueError("incompatible mixed batch or arithmetic configuration")
    a,d=c["events"],ordered["events"]
    if (a["0.embedding"]!=d["0.0.embedding"] or
            a["0.attn.residual"][1:]!=d["0.0.attn.residual"][1:] or
            a["0.attn.pre"]==d["0.0.attn.pre"]):
        raise ValueError("unexpected first arithmetic change")
    result={"case":path.name,"first":"0.attn.pre","changes":[]}
    def tokens(inputs):
        f=Feedback.unpack(b,bytes(inputs["control"]),bytes(inputs["samples"]))
        return [x.token for x in f.commits[:32]]
    left,right=tokens(cpu),tokens(back)
    for j,(x,y) in enumerate(zip(left,right,strict=True)):
        if x==y:
            continue
        scores=[candidates(head,[x,y],data,j,j) for data in (cpu,back)]
        if [s["ties"][0] for s in scores]!=[x,y]:
            raise ValueError("greedy tie ordering mismatch")
        result["changes"].append(dict(row=j,owner=b.requests[j].request_id,ids=[x,y],
                                      cpu=scores[0],ordered=scores[1]))
    print(json.dumps(result,allow_nan=False),flush=True)
    # For the two small batches reproduce the complete CPU layer-zero GEMM
    # at each original M. The ordered projection was already captured by PP0.
    boundary=Boundary.unpack([cpu[f"shard.{i}"] for i in range(4)])
    data={"cpu_boundary."+k:v[:32].clone() for k,v in vars(boundary).items()}
    if b.n<128:
        x=embedding[cpu["input"].long()][:,None].expand(-1,4,-1)
        y=pre_mix(x,*params)[0]
        if describe(y)!=a["0.attn.pre"]:
            raise ValueError("CPU mHC replay changed")
        data["cpu_attn_pre"]=y[:32].clone()
    for key,raw,route in (("cpu",cpu,"trace.24.gate.ids"),("ordered",back,"24.ids")):
        for field in (route,"hidden","logits"):
            data[key+"."+field]=raw[field][:32].clone()
    return b.requests[:32],cpu["input"][:32].clone(),data,meta


def audit(root):
    weights=tensors()
    for n,m in ((65,127),(129,8191)):
        x,y=(root/f"G1-M{i}" for i in (n,m))
        r,t,a,u=leading(x,weights)
        s,v,b,w=leading(y,weights)
        if (r!=s or u["config"]!=w["config"] or not torch.equal(t,v)
                or w[f"g1_{n}_source"]!=reference_digest(x/"back-32.safetensors")
                or not all((x/f"{i}.safetensors").samefile(y/f"{i}.safetensors")
                           for i in range(32))):
            raise ValueError("different owners, tokens, history or parent reference")
        diff={k:(a[k]!=b[k]).flatten(1).any(1).nonzero().flatten().tolist() for k in a}
        if any(rows for k,rows in diff.items() if k.startswith("ordered.")):
            raise ValueError("ordered decode changed across prompt shapes")
        print(json.dumps(dict(pair=[n,m],different_rows=diff)),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("/runs/retained82"))
    with torch.inference_mode():
        audit(p.parse_args().root)
