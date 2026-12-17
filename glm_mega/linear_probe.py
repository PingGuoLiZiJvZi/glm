"""Distinguish final conversion from accumulation order on a fixed DSA projection."""
import argparse
import torch
from safetensors.torch import load_file,save_file
from .weights import Weights, PREFIX
from .runtime import devices,execute,Program
from .cube import pack
from .protocol import Request,Batch
from .snapshot import compare
from .ordered import router_linear,linear,exp,sqrt,div
from .check_dsa import _index_norm,_compress


def main(native):
    f=load_file("/runs/pool15.safetensors")
    x=f["pre"]
    w=Weights().get(PREFIX+"layers.15.self_attn.indexer.wk.weight",0,runtime=True)
    i,j=7,49
    if native:
        import torch_npu
        torch.npu.set_device(0)
        ref=load_file("/runs/linear15.safetensors")
        x64=x.double()@w.double().T
        best=ref["fp"]
        print("FP64",x64[i,j].item(),"device",best[i,j].item(),"original",f["ik"][i,j].item())
        for width in (128,2048):
            mat=w.repeat(width//128,1)
            out=torch.nn.functional.linear(x.npu(),mat.npu()).cpu()[:,:128]
            acc=router_linear(x,mat)[:,:128]
            print("width",width,"bf16",out[i,j].item(),"fp32",acc[i,j].item(),
                  "acc differences",int((best!=acc).sum()),"bf16 differences",int((ref["bf"]!=out).sum()))
        norm=_index_norm(ref["bf"],f["gamma"],f["bias"],sqrt)
        pooled,_=_compress(norm,f["ig"],torch.empty(0,2,128),f["ape"],exp,div)
        print("normalized/pooled using alternate order",norm[i,26].item(),pooled[1,26].item())
        return
    with devices("build/libglm_control_05c9e8c5.so") as (d,):
        p=Program(d)
        a,b=d.put(x),d.put(pack(w))
        shape=(len(x),128)
        values={}
        for code,key,dtype in ((1,"bf",torch.bfloat16),(2,"fp",torch.float32)):
            dst=d.alloc(len(x)*128*dtype.itemsize)
            p.add(key,code,a,b,dst,4096,128,128,4096)
            values[key]=(dst,shape,dtype)
        batch=Batch(0,(Request(0,1,0,len(x),False,True),))
        p.freeze([batch.graph])
        p.bind([batch])
        execute([p])
        results={key:d.get(*desc) for key,desc in values.items()}
        compare(0,15,"conversion",results["fp"].bfloat16(),results["bf"])
        save_file(results,"/runs/linear15.safetensors")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    main(parser.parse_args().native)
