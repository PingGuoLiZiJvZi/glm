"""Single-rank DSA and MoE isolation with independent frozen sublayer inputs."""
import argparse
from contextlib import nullcontext
from pathlib import Path
import ctypes

import torch
from safetensors.torch import load_file

from .device import mapping
from .isolate import capture
from .ordered import exp, sqrt, div, linear, router_linear
from .reference import state_key
from .routed import Routed
from .runtime import devices, execute
from .snapshot import read, compare
from .weights import Weights, PREFIX


def build(w, dev, batch, data, state):
    p=Routed(dev,w,batch.graph,len(batch.requests),capture=True)
    p.layer=3
    prev=[]
    for r in batch.requests:
        prefix=state_key(r,3)
        prev.append({k:state[prefix+k] for k in ("kv","pools","tail")} if r.history else None)
    p.dsa(dev.put(data["trace.3.attn.pre"]),batch,prev)
    p.moe(dev.put(data["trace.3.ffn.pre"]))
    p.freeze([batch.graph])
    p.bind([batch])
    return p


def verify_layer(w, batch, data, state, capture_path):
    from .check_dsa import dsa
    from .check_moe import moe
    vals=load_file(capture_path)
    def weight(key,r):
        return w.get(PREFIX+"layers.3."+key,r,runtime=True)
    def verify(key,t,r):
        actual=vals.pop("3."+key)
        if key in ("scale","down_scale","expert_scale","expert_down_scale"):
            actual=actual[:,:1]
        compare(batch.batch_id,3,key,t,actual)
    dsa(data["trace.3.attn.pre"],weight,0,batch,state,3,verify,linear=linear,exp=exp,div=div,sqrt=sqrt)
    moe(data["trace.3.ffn.pre"],weight,0,verify,linear=router_linear,exp=exp,div=div)
    if vals:
        raise ValueError(f"incomplete layer 3 check {list(vals)}")
    print("layer 3 independent replay exact",batch.batch_id)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("steps",type=int,nargs="+")
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    w=Weights()
    if args.verify:
        import torch_npu
        torch.npu.set_device(0)
        print("native rank",mapping(ctypes.CDLL("libascendcl.so")))
    with nullcontext() if args.verify else devices() as ranks:
        for step in args.steps:
            batch,data,_=read(args.directory/f"{step}.safetensors")
            old=read(args.directory/f"{step-1}.safetensors")[1] if step else {}
            state={k[6:]:v for k,v in old.items() if k.startswith("state.")}
            path=args.directory/f"layer3-{step}.safetensors"
            if args.verify:
                verify_layer(w,batch,data,state,path)
            else:
                program=build(w,ranks[0],batch,data,state)
                print("isolated ticks",execute([program]))
                vals=program.read(batch.n)
                capture(vals,path)
                print("N",batch.n,"local hits",vals["3.table"][0,608].item(),
                      "CPU route differences",int((vals["3.ids"]!=data["trace.3.gate.ids"]).sum()))


if __name__=="__main__":
    main()
