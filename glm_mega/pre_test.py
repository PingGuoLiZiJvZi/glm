"""Compare the complete prefill mHC chain at the same in-place input."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .front import Front
from .protocol import Batch,Boundary,Request
from .runtime import devices,execute
from .snapshot import compare,finite
from .weights import Weights


def trial(dev, weights, root, n):
    size = 128 if n==128 else 1024 if n<=1024 else 2048
    with safe_open(root/f"P{size}/ordered-0.safetensors", framework="pt") as f:
        b=Boundary.unpack([f.get_tensor(f"shard.{r}") for r in range(4)])
    batch=Batch(0,(Request(0,1,0,n,False,True),))
    plan=Front(dev,weights,size,1)
    hidden=dev.put(b.hidden[:n])
    def guarded(t):
        box=torch.full((n+2,t[0].numel()),-77.,dtype=t.dtype)
        box[1:-1].copy_(t[:n].flatten(1))
        return dev.put(box),box
    out=[guarded(t) for t in (b.hidden,b.residual,b.post,b.comb)]
    ptr=[addr+box[0].nbytes for addr,box in out]
    plan.mhc((hidden,*ptr[1:]),"attn")
    if [cmd[0] for cmd in plan.ops]!=[28,2,29]:
        raise ValueError("unexpected projection sequence")
    for op in (plan.ops[0],plan.ops[2]):
        op[9:13]=ptr
    plan.ops[1][1]=ptr[1]
    for op in plan.ops:
        op[31]=batch.graph
    plan.freeze([batch.graph])
    plan.bind([batch]*7)
    # Reset the full in-place state on entry to the first iteration. Subsequent
    # iterations consume the just-produced residuals, post and combination.
    r=execute([plan])[0]
    samples=[[v/50 for v in a["ticks"].values()] for a in r]
    print(n,"first",samples[0],"median components",list(map(median,zip(*samples[1:]))),
          "median total",median(map(sum,samples[1:])),flush=True)
    result={}
    for name,(addr,box) in zip(("pre","residual","post","comb"),out):
        y=dev.get(addr,box.shape,box.dtype)
        compare(n,0,name+" guard",box[[0,-1]],y[[0,-1]])
        finite(name,y[1:-1])
        result[f"{n}.{name}"]=y[1:-1].clone()
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/runs"))
    parser.add_argument("--library",type=Path,required=True)
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--save",type=Path)
    action.add_argument("--check",type=Path)
    args=parser.parse_args()
    print("library",sha256(args.library.read_bytes()).hexdigest(),flush=True)
    weights=Weights()
    results={}
    with devices(args.library) as (d,):
        for n in (128,129,1024,2048):
            results.update(trial(d,weights,args.root,n))
    if args.save:
        save_file(results,args.save)
    else:
        with safe_open(args.check,framework="pt") as ref:
            if set(ref.keys())!=set(results):
                raise ValueError("mHC reference keys changed")
            for name,y in results.items():
                compare(0,0,name,ref.get_tensor(name),y)
        print("all four outputs exact for every size, including guards")


if __name__=="__main__":
    main()
