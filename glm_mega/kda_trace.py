"""Attribute a change between two independently frozen PP0 reductions."""
import argparse
import ctypes
import json
from pathlib import Path

from safetensors import safe_open
import torch

from .device import mapping
from .native_ties import pending, check_cpu, check
from .snapshot import compare, describe
from .weights import Weights


def audit(weights, directory, version, log):
    baseline=directory/version
    label=directory.name+"/0"
    canonical={}
    rows=pending(log,canonical)
    if any(case!=label for case,_,_ in set(canonical)|set(rows)):
        raise ValueError("expected just the corresponding prompt in the audit log")
    for layer in sorted({i for _,i,_ in canonical}):
        check_cpu(weights,directory.parent,label,layer,
                  {r:v for (_,i,r),v in canonical.items() if i==layer})
    with (safe_open(baseline/"ordered-0.safetensors",framework="pt") as old,
          safe_open(directory/"ordered-0.safetensors",framework="pt") as new):
        before,after=[json.loads(f.metadata()["record"]) for f in (old,new)]
        if (any(before[k]!=after[k] for k in ("batch","source","threads","device"))
                or before.get("kda_order","serial")!="serial" or after.get("kda_order")!="chunk16"):
            raise ValueError("need matching serial and chunk16 references")
        # Older ordered.py snapshots predate mixed and long-prompt dispatch.
        # For a complete, unpadded causal prompt the same reduction is used
        # with no extra lanes. Require an identical dispatcher elsewhere.
        changed_code={k for k,v in before["code"].items() if after["code"].get(k)!=v}
        permitted={"front_reference.py"}
        from .causal import SIZES
        req=after["batch"]["requests"]
        if len(req)==1 and not req[0]["history"] and req[0]["length"] in SIZES and req[0]["length"]%64==0:
            permitted.update(("ordered.py","causal.py"))
        if changed_code-permitted:
            raise ValueError(f"unreviewed arithmetic change {changed_code-permitted}")
        print("source changes",sorted(changed_code),flush=True)
        compare(label,0,"input",old.get_tensor("input"),new.get_tensor("input"))
        a,b=before["events"],after["events"]
        for rank in range(4):
            for field in ("embedding","attn.residual","attn.post","attn.comb","attn.pre",
                          "qkvbfg","forget","gate","conv"):
                k=f"{rank}.0.{field}"
                if a[k]!=b[k]:
                    raise ValueError(f"earlier divergence at {k}")
        if a["0.0.vk"]==b["0.0.vk"]:
            raise ValueError("first-layer VK was expected to use the changed order")
        changed,sets,first,selected=0,0,None,0
        for i in range(3,24):
            key=f"{i}."
            if i%4==3:
                x,y=[f.get_tensor(key+"selected") for f in (old,new)]
                selected+=int((x!=y).flatten(1).any(1).sum())
            left,right=[f.get_tensor(key+"ids") for f in (old,new)]
            diff=(left!=right).any(1)
            different_set=(left.sort(1).values!=right.sort(1).values).any(1)
            needed={r:v for (_,j,r),v in rows.items() if j==i}
            if not diff.any() and not needed:
                continue
            x,y=[f.get_tensor(key+"ffn.pre") for f in (old,new)]
            if ((x==y).all(1)&diff).any():
                raise ValueError(f"same hidden input changed route at layer {i}")
            # Recompute each full gate matrix in its original native shape.
            v1,_=check(weights,directory,label.replace(directory.name,version),i,{})
            v2,_=check(weights,directory.parent,label,i,needed)
            for f,events in ((old,a),(new,b)):
                t=f.get_tensor(key+"ffn.output")
                desc=describe(t)
                if any(events[f"{r}.{key}ffn.output"]!=desc for r in range(4)):
                    raise ValueError(f"missing downstream FFN event at layer {i}")
            if first is None and diff.any():
                r,j=(left!=right).nonzero()[0].tolist()
                pair=[int(left[r,j]),int(right[r,j])]
                first=dict(layer=i,row=r,slot=j,pair=pair,serial=v1[r,pair].tolist(),
                           chunk=v2[r,pair].tolist(),set_changed=bool(different_set[r]))
            changed+=int(diff.sum())
            sets+=int(different_set.sum())
        print(json.dumps(dict(case=label,first_route=first,route_rows=changed,
                              set_rows=sets,selection_rows=selected,unresolved=0)),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("log",type=Path)
    parser.add_argument("--baseline",default="325cd976")
    args=parser.parse_args()
    import torch_npu
    torch.npu.set_device(0)
    if mapping(ctypes.CDLL("libascendcl.so")) not in ([8],[9]):
        raise RuntimeError("need one development card")
    audit(Weights(),args.directory,args.baseline,args.log)
