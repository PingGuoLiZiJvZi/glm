"""Isolate arithmetic differences within PP1, holding its boundary fixed."""
from pathlib import Path
import argparse
import ctypes
import torch

from . import ordered, ordered_pool
from .attention import attention
from .back_delta import explain, original_shape, require_cpu_threads
from .back_reference import LAYERS, check_binding, handoff
from .check_mhc import _replay as mhc
from .device import mapping
from .int_mm import DotProduct
from .protocol import Boundary, Batch, Feedback
from .recurrent import recurrent
from .reference import post_mix, run, Trace
from .snapshot import compare, read
from .weights import Weights, PREFIX, HEAD


def audit(root,owners,case="D64",*,step=None,weights=None):
    path=root/case
    if step is None:
        step=64 if case=="D64" else 32
    batch,parts,meta,original_fb=handoff(path,step)
    require_cpu_threads(meta["config"])
    b=Batch(step,tuple(batch.requests[i] for i in owners))
    if b.mode!="decode" or batch.row_map!=tuple(range(batch.n)) or batch.sample_rows[:max(owners)+1]!=tuple(range(max(owners)+1)):
        raise ValueError("expected request-ordered, sampled decode prefix")
    saved,full,original=read(path/f"back-{step}.safetensors",
            include=lambda k:k in ("hidden","logits","control","samples") or k.endswith((".ids",".prob")))
    check_binding(batch,meta,saved,original)
    fb=Feedback.unpack(batch,bytes(full["control"]),bytes(full["samples"]))
    h=full["hidden"][owners]
    logits=full["logits"][owners]
    prior={}
    if case=="G2":
        from .back_chunks_delta import prefix
        base,committed=prefix(path,batch,owners,meta["config"])
        prior=base if committed is None else committed
    for i in (owners if case!="G2" else ()):
        prev,tensors,info=read(path/f"{i}.safetensors",
                  include=lambda k:k.startswith("state.") and int(k.split(".")[3])>=24)
        if (prev.requests[0].request_id!=i or prev.requests[0].end!=4096
                or info["config"]!=meta["config"]):
            raise ValueError("wrong owner prefix")
        prior.update({k[6:]:v for k,v in tensors.items()})
    boundary=Boundary.unpack([parts[f"shard.{i}"] for i in range(4)])
    x=Boundary(**{k:v[owners] for k,v in vars(boundary).items()})
    w=Weights() if weights is None else weights
    canonical,ascend={},{}
    def capture(i,name,v):
        if (i==24 and name in ("attn.residual","attn.pre","attn.comb","attn.post") or
                name in ("gate.ids","ffn.pre")):
            canonical[i,name]=v.flatten(1)
    def check(i,name,r,v):
        if r:
            return
        if name in ("ids","prob"):
            compare(step,i,name,full[f"{i}.{name}"][owners],v)
        if (i==24 and name.startswith("attn.")) or name=="ffn.pre":
            ascend[i,name]=v.flatten(1)
    if case=="D64":
        cpu_h,cpu_l,cpu=explain(w,path,batch,prior,boundary,full,original_fb,fb,
                                observe=capture,owners=owners)
    else:
        # The mixed and G2 controls have already reproduced frozen
        # hidden and all vocabulary scores with these projection widths.
        mode=original_shape(batch,owners,owners,meta["config"])
        if case=="G2":
            mode.n=128
        with mode:
            (cpu_h,cpu_l,cpu),_=run(w,b,x,prior,Trace(observe=capture),24,45)
    # The ordered full-batch trace already contains every routing decision
    # and final score. Only the inputs to the first changed routers are absent.
    first=[next((i for i in LAYERS if not torch.equal(canonical[i,"gate.ids"][j],
                                                      full[f"{i}.ids"][owner])),None)
           for j,owner in enumerate(owners)]
    stop=max((i for i in first if i is not None),default=24)+1
    with DotProduct():
        ordered.replay(w,b,None,prior,stop,check,boundary=x,
                       pp1_mixed=batch if batch.mode=="mixed" else None,
                       recur=recurrent,attention_impl=attention,select_impl=ordered_pool.select)
    key=PREFIX+"layers.24."
    high=mhc(post_mix(x),*(w[key+"attn_hc."+s] for s in ("fn","scale","base")),
             w[key+"input_layernorm.weight"],high_precision=True)
    print("ordered replay through",stop-1,"using frozen",case,step,"hidden and logits for",[r.request_id for r in b.requests])
    for j,i in enumerate(owners):
        compare(step,24,"attn.residual",canonical[24,"attn.residual"][j],ascend[24,"attn.residual"][j])
        for name,fp64 in zip(("attn.pre","attn.post","attn.comb"),high,strict=True):
            a=canonical[24,name][j]
            d=ascend[24,name][j]
            diff=(a!=d).nonzero()
            if len(diff):
                pos=int(diff[0,0])
                print(b.requests[j].request_id,"first mHC difference",24,name,pos,"cpu/ordered/high",
                      a[pos].item(),d[pos].item(),fp64[j].flatten()[pos].item())
                break
        layer=first[j]
        if layer is not None:
            u=canonical[layer,"gate.ids"][j]
            v=full[f"{layer}.ids"][i]
            prefix=PREFIX+f"layers.{layer}.mlp.gate."
            weight=w[prefix+"weight"].double()
            bias=w[prefix+"e_score_correction_bias"].double()
            for label,values,expected in (("cpu",canonical,u),("ordered",ascend,v)):
                scores=weight.mv(values[layer,"ffn.pre"][j].double()).sigmoid()+bias
                top=scores.argsort(descending=True,stable=True)[:9]
                print(b.requests[j].request_id,"first different route",layer,label,expected.tolist(),
                      "FP64",top.tolist(),"margin",float(scores[top[7]]-scores[top[8]]))
        picks=[cpu.commits[j].token,fb.commits[i].token]
        weights=w[HEAD][picks].double()
        for label,hidden,scores in (("cpu",cpu_h,cpu_l),("ordered",h,logits)):
            row=scores[j].float()
            print(b.requests[j].request_id,label,"ids",picks,"ties",(row==row.max()).nonzero().flatten().tolist(),
                  "scores",row[picks].tolist(),"FP64",weights.mv(hidden[j].double()).tolist())


if __name__=="__main__":
    import torch_npu
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("owners",nargs="+",type=int)
    p.add_argument("--case",default="D64",choices=("D64","M128","G1-M65","G1-M127","G1-M129"))
    p.add_argument("--root",type=Path,default=Path("/runs/retained82"))
    args=p.parse_args()
    if mapping(ctypes.CDLL("libascendcl.so"))!=[8]:
        raise RuntimeError("expected physical NPU 8")
    torch.npu.set_device(0)
    audit(args.root,args.owners,args.case)
