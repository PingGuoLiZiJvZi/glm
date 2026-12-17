"""Isolate compression against a frozen ordered prefix, no full model launch."""
from pathlib import Path
import argparse
import torch
from safetensors.torch import load_file,save_file
from .protocol import Boundary,Batch,Request
from .snapshot import read,compare,describe
from .weights import Weights,EMBED,PREFIX
from .reference import post_mix
from .ordered import mhc,linear,exp,div,sqrt
from .check_dsa import _index_norm,_compress,_four
from .runtime import devices,execute,Program
from .routed import Routed


def prepare(directory,layer,path):
    b,t,m=read(directory/"ordered-0.safetensors")
    w=Weights()
    import torch_npu
    torch.npu.set_device(0)
    x=w[EMBED][t["input"].long()][:,None].expand(-1,4,-1)
    for i in range(layer+1):
        def weight(k):
            return w.get(f"{PREFIX}layers.{i}."+k,0,runtime=True)
        for kind in ("attn","ffn"):
            pre,p,c=mhc(x,*(weight(kind+"_hc."+s) for s in ("fn","scale","base")),
                        weight(("input_layernorm" if kind=="attn" else "post_attention_layernorm")+".weight"),
                        exp=exp,sqrt=sqrt,div=div)
            assert describe(pre)==m["events"][f"0.{i}.{kind}.pre"]
            if i==layer:
                break
            x=post_mix(Boundary(t[f"{i}.{kind}.output"],x,p.unsqueeze(2),c))
    def idx(k):
        return weight("self_attn.indexer."+k)
    ik=torch.nn.functional.linear(pre.npu(),idx("wk.weight").npu()).cpu()
    ig=linear(pre,idx("index_kpool_compress_gate"))
    assert describe(ik)==m["events"][f"0.{layer}.ik"]
    assert describe(ig)==m["events"][f"0.{layer}.ig"]
    gamma,bias,ape=map(idx,("k_norm.weight","k_norm.bias","index_kpool_compress_ape"))
    norm=_index_norm(ik,gamma,bias,sqrt)
    pools,tail=_compress(norm,ig,torch.empty(0,2,128),ape,exp,div)
    compare(0,layer,"pools",t[f"0.{layer}.pools.0"],pools)
    k=norm[4:8,26]
    g=ig[4:8,26].float()+ape[:,26]
    scores=exp(g-g.max())
    probs=div(scores,scores.sum().expand_as(scores))
    print("reconstructed",k.tolist(),g.tolist(),probs.tolist(),"sum",
          _four(k*probs,0).item(),"FP64",float((k.double()*g.double().softmax(0)).sum()))
    save_file(dict(pre=pre,ik=ik,ig=ig,gamma=gamma,bias=bias,ape=ape,norm=norm,pools=pools),path)


def run(layer,path):
    from .isolate import inspect
    t=load_file(path)
    n=len(t["ik"])
    w=Weights()
    with devices("build/libglm_control_05c9e8c5.so") as (d,):
        orig=Batch(0,(Request(0,1,0,n,False,True),))
        p=Routed(d,w,orig.graph,1,capture=True)
        p.layer=layer
        p.dsa(d.put(t["pre"]),orig)
        p.ops=p.ops[:p.labels.index(f"{layer}.indexer")+1]
        p.labels=p.labels[:len(p.ops)]
        p.freeze([orig.graph])
        p.bind([orig])
        execute([p])
        vals=p.read(n)
        for k in ("ik","ig","pools.0"):
            inspect(k,t[k.split(".")[0]],vals[f"{layer}."+k])
        # Expose the same normalized keys before full groups discard them.
        rows=Batch(1,[Request(i,1,0,1,False,True) for i in range(n)])
        p2=Routed(d,w,rows.graph,n)
        kv,pools,tails,table,stride=p2.paged(rows,None)
        op=p.ops[-1]
        p2.add("keys",20,*op[1:9],kv,pools,tails,table,stride,*op[14:16])
        p2.freeze([rows.graph])
        p2.bind([rows])
        execute([p2])
        out=d.get(tails,(n,3,2,128),torch.float32)[:,0]
        inspect("norm",t["norm"],out[:,0])
        inspect("gates",t["ig"].float(),out[:,1])
        print("measured keys",out[4:8,0,26].tolist(),"pool",vals[f"{layer}.pools.0"][1,26].item())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prepare",action="store_true")
    args=ap.parse_args()
    directory=Path("/runs/natural-0")
    if args.prepare:
        prepare(directory,15,"/runs/pool15.safetensors")
    else:
        run(15,"/runs/pool15.safetensors")
