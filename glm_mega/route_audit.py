"""Check whether changed Top-8 rankings follow from earlier BF16 differences."""
import argparse
from pathlib import Path

import torch
from safetensors import safe_open

from .weights import PREFIX, Weights
from .snapshot import read, compare


def audit(step, layer, gate, bias, cpu, dev):
    key=f"trace.{layer}."
    original=cpu[key+"gate.ids"].int()
    actual=dev.get_tensor(f"{layer}.ids")
    changed=(original!=actual).any(1)
    if not changed.any():
        return
    # Include changed order and experts just outside Top-8, not just the set.
    logits=dev.get_tensor(f"{layer}.router")
    rank=cpu[key+"gate.scores"]
    compare(step,layer,"cpu.ids",rank.argsort(dim=1,descending=True,stable=True)[:,:8].int(),original)
    rescored=logits.double().sigmoid()+bias.double()
    x=cpu[key+"ffn.pre"]
    y=dev.get_tensor(f"{layer}.ffn.pre")
    ranked=[]
    for label,pre,ids,score in (("original",x,original,rank),("device",y,actual,rescored)):
        z=pre[changed].double() @ gate.double().T
        truth=z.sigmoid()+bias.double()
        top=truth.argsort(dim=1,descending=True,stable=True)
        got=ids[changed]
        if not torch.equal(top[:,:8].int(),got):
            diff=(top[:,:8]!=got).nonzero()[0]
            r,j=diff.tolist()
            a,b=top[r,j],got[r,j]
            raise ValueError(f"{label} check FP32 tie layer={layer} row={r} rank={j} "
                             f"scores={score[changed][r,[a,b]]}, FP64={truth[r,[a,b]]}")
        margin=truth.gather(1,top[:,7:8])-truth.gather(1,top[:,8:9])
        ranked.append((label,float(margin.min())))
    row,j=(original!=actual).nonzero()[0].tolist()
    pair=[int(original[row,j]),int(actual[row,j])]
    print(step,layer,"rows changed",int(changed.sum()),"changed set",
          int((original.sort(1).values!=actual.sort(1).values).any(1).sum()),
          "min FP64 gap",ranked,"first row,slot",row,j,"ids",pair,
          "scores",rank[row,pair].tolist(),rescored[row,pair].tolist())


def main():
    p=argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("steps",nargs="+",type=int)
    p.add_argument("--depth",type=int,default=5)
    a=p.parse_args()
    weights=Weights()
    for i in a.steps:
        _,data,_=read(a.directory/f"{i}.safetensors")
        with safe_open(a.directory/f"front{a.depth}-{i}-0.safetensors",framework="pt") as f:
            for layer in range(3,a.depth):
                base=f"{PREFIX}layers.{layer}.mlp.gate."
                audit(i,layer,weights[base+"weight"],weights[base+"e_score_correction_bias"],data,f)


if __name__=="__main__":
    main()
