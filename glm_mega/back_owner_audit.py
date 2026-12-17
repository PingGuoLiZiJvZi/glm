"""Locate the first G3/G6 arithmetic change and check the actual word candidates.

No model loop. Only the input embedding, layer 0 mHC and selected vocabulary
rows are read. For resumed requests retain the changed-input provenance.
"""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path

from safetensors import safe_open
import torch

from . import ordered
from .check_mhc import _replay
from .device import mapping
from .mhc_cube_ref import split_dot
from .protocol import Feedback
from .reference import pre_mix
from .snapshot import describe, read
from .stage_record import _metadata
from .weights import EMBED, HEAD, MODEL, PREFIX


def tensors():
    name="quant_model_weights.safetensors.index.json"
    raw=(MODEL/name).read_bytes()
    index=json.loads(raw)["weight_map"]
    def get(key):
        with safe_open(MODEL/index[key],framework="pt") as f:
            return f.get_tensor(key)
    fields=("attn_hc.fn","attn_hc.scale","attn_hc.base","input_layernorm.weight")
    return (name,sha256(raw).hexdigest(),get(EMBED),get(HEAD),
            [get(PREFIX+"layers.0."+k) for k in fields])


def first(path,step,tokens,emb,params,cpu):
    ref=_metadata(path/f"ordered-{step}.safetensors")
    if (ref["source"]!=cpu["config"] or len(tokens)<128 or
            ref["tensors"]["input"]!=describe(tokens)):
        raise ValueError("different arithmetic replay inputs")
    x=emb[tokens.long()]
    if describe(x)!=cpu["events"]["0.embedding"] or describe(x)!=ref["events"]["0.0.embedding"]:
        raise ValueError("embedding already differs")
    x=x[:,None].expand(-1,4,-1).contiguous()
    y=pre_mix(x,*params)[0]
    z=_replay(x,*params,projection=split_dot,exp=ordered.exp,sqrt=ordered.sqrt,div=ordered.div)[0]
    if describe(y)!=cpu["events"]["0.attn.pre"] or describe(z)!=ref["events"]["0.0.attn.pre"]:
        raise ValueError("layer 0 pre did not reproduce the original arithmetic")
    diff=(y!=z).nonzero()
    if not len(diff):
        raise ValueError("no difference at the expected first tensor")
    row,col=diff[0].tolist()
    precise=_replay(x[row:row+1],*params,high_precision=True)[0][0,col]
    return dict(layer=0,tensor="attn.pre",row=row,col=col,input=int(tokens[row]),
                cpu=float(y[row,col]),ordered=float(z[row,col]),fp64_to_bf16=float(precise))


def candidates(head,ids,inputs,row,slot):
    scores=inputs["logits"][slot].float()
    tied=(scores==scores.max()).nonzero().flatten().tolist()
    values=head[ids].double().mv(inputs["hidden"][row].double())
    return dict(ties=tied,bf16=scores[ids].tolist(),fp64=values.tolist())


def compare_step(path,step,weights):
    name,digest,emb,head,params=weights
    src=path/"cab1f8b5-finish"
    keys=("hidden","logits","control","samples","input")
    b,a,ma=read(src/f"{step}.safetensors",include=keys.__contains__)
    other,d,md=read(path/f"back-{step}.safetensors",include=keys.__contains__)
    if (other!=b or ma["config"]!=md["config"] or ma["config"][name]!=digest or
            torch.get_num_threads()!=ma["config"]["threads"]):
        raise ValueError("audit needs the original input, checkpoint and CPU thread count")
    def unpack(v):
        return Feedback.unpack(b,bytes(v["control"]),bytes(v["samples"]))
    left,right=unpack(a),unpack(d)
    changes=[]
    slot=0
    for req,c,f in zip(b.requests,left.commits,right.commits,strict=True):
        if not req.sample:
            continue
        if c.token!=f.token:
            pair=[c.token,f.token]
            row=b.sample_rows[slot]
            cpu=candidates(head,pair,a,row,slot)
            back=candidates(head,pair,d,row,slot)
            if [cpu["ties"][0],back["ties"][0]]!=pair:
                raise ValueError("greedy tie rule failed")
            changes.append(dict(owner=c.request_id,row=row,ids=pair,cpu=cpu,ordered=back))
        slot+=1
    if not changes:
        return
    detail=dict(case=path.name,step=step,changes=changes)
    if "follow" in md:
        detail["changed_input_rows"]=md["follow"]["changed"]
    else:
        detail["first"]=first(src,step,a["input"],emb,params,ma)
    print(json.dumps(detail,allow_nan=False),flush=True)


if __name__=="__main__":
    import torch_npu
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("--root",type=Path,default=Path("/runs/retained82"))
    a=args.parse_args()
    if mapping(ctypes.CDLL("libascendcl.so"))!=[8]:
        raise ValueError("expected development card 8 only")
    torch.npu.set_device(0)
    with torch.inference_mode():
        weights=tensors()
        # The two capacities share step 0. The device and reference comparisons
        # already cover every rebuilt row against the 14-page baseline.
        for name,steps in (("G6-14",(0,1)),("G3",range(5))):
            for step in steps:
                compare_step(a.root/name,step,weights)
