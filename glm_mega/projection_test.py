"""Compare the Cube FP32 accumulator with native implementations at P128."""
import argparse
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file

from .front import Front
from .runtime import devices,execute
from .weights import Weights,PREFIX
from .snapshot import read,describe,compare

ROOT=Path("/runs/P128")
FILE=ROOT/"projection.safetensors"


def shapes(w):
    def get(layer,key):
        return w.get(f"{PREFIX}layers.{layer}."+key,0,runtime=True)
    def kda(key):
        return get(0,"self_attn."+key+"_proj.weight")
    yield "qkvbfg",torch.cat([kda(c) for c in ("q","k","v","b","forget_gate.f_a","g_a")])
    yield "o_proj",kda("o")
    yield "forget",kda("forget_gate.f_b")
    for name,key in (("ik","wk"),("ig","index_kpool_compress_gate"),("iw","weights_proj")):
        yield name,get(15,"self_attn.indexer."+key+(".weight" if name!="ig" else ""))
    yield "router",get(3,"mlp.gate.weight")


def capture(w):
    b,t,m=read(ROOT/"ordered-0.safetensors")
    with devices() as (d,):
        p=Front(d,w,b.graph,1,capture=True)
        x=p.mhc(p.embed(t["input"]),"attn")[0]
        for name,mat in shapes(w):
            # Use the same frozen BF16 row prefixes to test different K,N tilings.
            p.linear(name,x,mat,ldx=4096,fp32=True)
        p.freeze([b.graph])
        p.bind([b])
        execute([p])
        v=p.read(b.n)
        assert describe(v["0.attn.pre"])==m["events"]["0.0.attn.pre"]
        save_file(v,FILE)
        print("projection inputs match and FP32 panels captured")


def native(w):
    import torch_npu
    torch.npu.set_device(0)
    t=load_file(FILE)
    _,_,m=read(ROOT/"ordered-0.safetensors")
    _,_,old=read(ROOT/"native-bf16/ordered-0.safetensors")
    for name,mat in shapes(w):
        n,k=mat.shape
        ref=t["0."+name]
        src=t["0.attn.pre"][:,:k].contiguous()
        x=src.npu()
        v=mat.contiguous().npu()
        out=torch.nn.functional.linear(x,v).cpu()
        fp=torch.mm(x,v.T,out_dtype=torch.float32).cpu()
        # The candidate keeps all K products, distributing work along N in
        # complete waves (20 panels). Only the final panel may need padding.
        def panels():
            result=[]
            for block in v.split(2560):
                if len(block)<2560:
                    padded=torch.nn.functional.pad(block,(0,0,0,2560-len(block)))
                else:
                    padded=block
                result.append(torch.mm(x,padded.T,out_dtype=torch.float32)[:len(x),:len(block)].cpu())
            return torch.cat(result,1)
        full=panels()
        if name=="qkvbfg":
            d=(ref.bfloat16()!=out).nonzero()
            if not len(d):
                d=(ref.bfloat16()!=fp.bfloat16()).nonzero()
            print("matches stored event",[(describe(r.bfloat16())==u["events"]["0.0.qkvbfg"])
                                            for r,u in ((ref,old),(ref,m))])
            if len(d):
                i,j=d[0].tolist()
                print("first",i,j,"BF16",out[i,j].item(),"native FP32",fp[i,j].item(),
                      "panel",ref[i,j].item(),"FP64",src[i].double().dot(mat[j].double()).item())
        print(name,n,k,"BF16 direct",int((ref.bfloat16()!=out).sum()),"native FP32",
              int((ref!=fp).sum()),int((ref.bfloat16()!=fp.bfloat16()).sum()),
              "full",int((ref!=full).sum()),int((ref.bfloat16()!=full.bfloat16()).sum()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    args=parser.parse_args()
    (native if args.native else capture)(Weights())
