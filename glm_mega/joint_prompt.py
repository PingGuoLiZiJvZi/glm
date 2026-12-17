"""Independent prompt-only replay for joint irregular batches.

Keep the verified decode owners in their original arithmetic order. Save only
the changed owner, including its recurrent state at each real block boundary.
"""
import ctypes
from functools import partial
import os
from pathlib import Path
from time import monotonic

import torch

from . import kda_order, masked, ordered_pool
from .attention import attention
from .back_prompts import NativeRanks
from .back_reference import commit_state, finish
from .continued_attention import continuation
from .device import mapping
from .front_reference import _scatter
from .int_mm import DotProduct
from .ordered import replay
from .protocol import Batch, Boundary
from .recurrent import recurrent
from .snapshot import compare, describe, fingerprint, read, write
from .weights import Weights

CASES=(("G2",63),("G2",64),("G2",65),("G1-M8191",32))


def order(b,side):
    req,=b.requests
    block=kda_order.eligible(b)
    short=side and kda_order.short_continuation(b)
    return dict(kda="chunk16+tail" if block or short else "serial",
                mhc="split" if b.n>=(65 if side else 128) else "vector",
                attention="selected-2064" if req.history else "masked+tail")


def file(root,name,step,side):
    return root/"joint-prompts"/name/f"pp{side}-{step}.safetensors"


def retained_front(root,b,ids,config):
    """Trim the already computed 8128+31 reference to the prompt alone."""
    def include(key):
        return (key=="input" or key.startswith("shard.") or
                key.endswith((".ids",".prob",".selected",".vk",".conv",".router")) or
                (key.startswith("0.") and key.endswith(".32")))
    batch,source,info=read(root.parent/"G1-M8191/ordered-32.safetensors",include=include)
    if (batch!=b or info["source"]!=config or info["kda_order"]!="chunk16+tail"
            or info["aligned_prompt"]!=8128 or info["mhc_order"]!="split"):
        raise ValueError("different retained G1 arithmetic or input")
    compare(32,0,"G1 inputs",source["input"],ids)
    result={}
    for key,v in source.items():
        if key.endswith((".vk",".conv")):
            result[key]=v[-1:].clone()
        elif key.endswith((".ids",".prob",".selected",".router")):
            result[key]=v[32:].clone()
        elif key.startswith("0.") and key.endswith(".32"):
            result[key[:-2]+"0"]=v
    whole=Boundary.unpack([source[f"shard.{r}"] for r in range(4)])
    return result,Boundary(**{k:v[32:] for k,v in vars(whole).items()})


def evaluate(weights,mapper,b,ids,state,front):
    side=int(front is not None)
    result={}
    def capture(i,field,rank,x):
        if field in ("conv","vk"):
            result[f"{rank}.{i}.{field}"]=x.clone()
        elif not rank:
            if field.startswith(("kv.","pools.","tail.")):
                result[f"0.{i}.{field}"]=x.clone()
            elif field in ("ids","prob","selected","router"):
                result[f"{i}.{field}"]=x.clone()
            elif i==0 and field in ("kda","qkvbfg"):
                result[f"first.{field}"]=x.clone()
    start=monotonic()
    def progress(i,out):
        if i%8==7 or i==44:
            print("step",b.batch_id,"through",i,"seconds",round(monotonic()-start,2),flush=True)
    recur=kda_order.recurrent if kda_order.eligible(b) else recurrent
    if side and kda_order.short_continuation(b):
        recur=kda_order.continued
    att=continuation if b.requests[0].history else partial(masked.ragged,tail=attention)
    with DotProduct():
        last=replay(weights,b,None if side else ids,state,45 if side else 24,capture,
                    boundary=front,rank_map=mapper,recur=recur,attention_impl=att,
                    select_impl=ordered_pool.block_select,layer_output=progress)
    if side:
        h,logits,ack=finish(weights,b,last)
        result.update(hidden=h,logits=logits)
        for k,v in zip(("control","samples"),ack.pack(),strict=True):
            result[k]=torch.tensor(list(v),dtype=torch.uint8)
    return result,last


def generate(root,weights,mapper):
    state={}
    parents=[None,None]
    for name,step in CASES:
        b,values,metadata=read(root/name/f"{step}.safetensors",include=("input",).__contains__)
        req=b.requests[-1]
        if (req.decode or not all(r.decode for r in b.requests[:-1])
                or b.row_map!=tuple(range(b.n)) or len(b.requests)-1+req.length!=b.n):
            raise ValueError("expected a single trailing prompt")
        work=Batch(step,(req,))
        inputs=values["input"][-req.length:]
        if not req.history:
            state.clear()
            parents=[None,None]
        front=None
        for side in (0,1):
            target=file(root,name,step,side)
            source=dict(config=metadata["config"],input=fingerprint(inputs),
                        order=order(work,side),previous=parents[side],
                        boundary=([describe(v) for v in vars(front).values()] if side else None))
            start=monotonic()
            if target.exists():
                saved,result,info=read(target)
                if saved!=work or info!=source:
                    raise ValueError(f"unrelated reference {target}")
            else:
                if name=="G1-M8191" and not side:
                    result,last=retained_front(root,b,values["input"],metadata["config"])
                else:
                    result,last=evaluate(weights,mapper,work,inputs,state,front)
                if not side:
                    result.update({f"shard.{j}":v.clone() for j,v in enumerate(last.pack())})
                write(target,work,result,**source)
                os.chown(target,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))
            if not side:
                front=Boundary.unpack([result[f"shard.{j}"] for j in range(4)])
                _scatter(work,result,state)
            else:
                commit_state(work,result,state)
            from .back_record import reference_digest
            parents[side]=reference_digest(target)
            print(name,step,"PP",side,"rows",req.length,"s",round(monotonic()-start,2),
                  parents[side],flush=True)


if __name__=="__main__":
    import torch_npu
    if mapping(ctypes.CDLL("libascendcl.so"))!=[8]:
        raise ValueError("one isolated reference rank required")
    torch.npu.set_device(0)
    mapper=NativeRanks(1)
    try:
        with torch.inference_mode():
            generate(Path("/runs/retained82"),Weights(),mapper)
    finally:
        mapper.close()
