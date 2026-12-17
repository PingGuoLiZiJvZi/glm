"""Real layer 0 KDA with nonzero-state continuations and the original reduction order."""
import argparse
import ctypes
import json
import os
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

from .device import mapping
from .front import Front, BF
from .kda_blocks import bind_chunks
from .mhc_cube_ref import split_dot
from .ordered import mhc,kda,linear,exp,sqrt,div
from .protocol import Batch,Request
from .runtime import Program,devices,execute
from .snapshot import compare,describe
from .weights import Weights,EMBED,PREFIX


def native(w,n,path):
    from .recurrent import recurrent as old
    from .kda_order import recurrent as new
    with safe_open(f"/runs/P{n}/ordered-0.safetensors",framework="pt") as f:
        tokens=f.get_tensor("input")
        events=json.loads(f.metadata()["record"])["events"]
    def same(k,x):
        if describe(x)!=events["0.0."+k]:
            raise ValueError(f"P{n} changed source {k}")
        return x
    def layer(key,r=None):
        return w.get(PREFIX+"layers.0."+key,r,runtime=True)
    def att(key):
        return layer("self_attn."+key,0)
    def mat(key):
        return att(key+"_proj.weight")
    x=w[EMBED][tokens.long()][:,None].expand(-1,4,-1)
    h,_,_=mhc(x,*(layer("attn_hc."+s) for s in ("fn","scale","base")),
              layer("input_layernorm.weight"),exp=exp,sqrt=sqrt,div=div,projection=split_dot)
    same("attn.pre",h.flatten(1))
    q=same("qkvbfg",linear(h,torch.cat([mat(s) for s in ("q","k","v","b","forget_gate.f_a","g_a")])))
    a=same("forget",linear(q[:,6160:6288],mat("forget_gate.f_b")))
    g=same("gate",linear(q[:,6288:],mat("g_b")))
    filt=torch.stack([att(c+"_conv1d.weight") for c in "qkv"]).view(3,16,128,4)
    raw=q[:,:6144].reshape(n,3,16,128)
    data={"qkv":q,"forget":a,"gate":g}
    for mode,func in (("serial",old),("chunk",new)):
        _,state,y=kda(raw,q[:,6144:6160],a.view(n,16,128),g.view(n,16,128),filt,
                      att("forget_gate.A_log").view(16,1),att("forget_gate.dt_bias").view(16,128),
                      att("o_norm.weight"),torch.zeros_like(raw[:3]),torch.zeros(16,128,128),
                      exp=exp,sqrt=sqrt,div=div,recur=func)
        out=y.bfloat16().flatten(1)
        if mode=="serial":
            same("vk",state[None])
            same("kda",out)
        data[mode+".state"]=state
        data[mode+".out"]=out
    diff=data["serial.out"]!=data["chunk.out"]
    if diff.any():
        i,j=diff.nonzero()[0].tolist()
        print(n,"layer 0 rank 0 KDA differing words",int(diff.sum()),"first row/column",i,j,
              "serial/chunk",float(data["serial.out"][i,j]),float(data["chunk.out"][i,j]),flush=True)
    save_file({name:x.contiguous() for name,x in data.items()},path)
    os.chown(path,int(os.environ["GLM_UID"]),int(os.environ["GLM_GID"]))


def check(d,w,n,data):
    f=Front(d,w,n+1,2)
    f.kda(f.scratch("pre",4096))
    template=next(op for op in f.ops if op[0]==12)
    for ptr,k in zip(template[1:4],("qkv","forget","gate")):
        d.put(data[k],ptr)
    conv_guard=torch.full((2,3,3,16,128),-67.,dtype=BF)
    vk_guard=torch.full((2,16,128,128),13.25)
    y_guard=torch.full((n+1,2048),-57.,dtype=BF)
    def clear():
        for i,x in enumerate((conv_guard,vk_guard,y_guard),8):
            d.put(x,template[i])
    def run(begin,rows,rep):
        p=Program(d)
        op=template.copy()
        for idx,width in ((1,6416),(2,2048),(3,2048),(10,2048)):
            op[idx]+=begin*width*2
        p.ops,p.labels=[op],["kda"]
        batch=Batch(0,(Request(0,1,begin,rows,False,begin+rows==n,begin),))
        p.freeze([batch.graph])
        p.bind([batch]*rep)
        return [r["ticks"]["kda"]/50 for r in execute([p])[0]]
    def verify(mode):
        y=d.get(template[10],y_guard.shape)
        compare(n,0,"output",data[mode+".out"],y[:n])
        compare(n,0,"output guard",y_guard[n:],y[n:])
        c=d.get(template[8],conv_guard.shape)
        compare(n,0,"conv",data["qkv"][-3:,:6144].reshape(c[0].shape),c[0])
        compare(n,0,"conv guard",conv_guard[1],c[1])
        vk=d.get(template[9],vk_guard.shape,torch.float32)
        compare(n,0,"vk",data[mode+".state"],vk[0])
        compare(n,0,"vk guard",vk_guard[1],vk[1])
    for mode in ("serial","chunk"):
        if mode=="chunk":
            bind_chunks(f)
        clear()
        times=run(0,n,6)
        print(n,mode,"first_us",times[0],"steady_us",times[1:],"median_us",median(times[1:]),flush=True)
        verify(mode)
    if n==1024:
        clear()
        run(0,512,1)
        run(512,512,1)
        verify("chunk")
        print("512+512 continuation with live taps and state exact",flush=True)
    print(n,"both orders, states, outputs and guards exact",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    parser.add_argument("--rows",nargs="+",type=int,default=[512,1024,2048])
    parser.add_argument("--library",type=Path,default=Path("build/libglm_mega.so"))
    args=parser.parse_args()
    weights=Weights()
    paths={n:f"/runs/block-real-{n}.safetensors" for n in args.rows}
    if args.native:
        import torch_npu
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so")) not in ([8],[9]):
            raise ValueError("need a single development device")
        for n,path in paths.items():
            native(weights,n,path)
    else:
        with devices(args.library) as (dev,):
            for n,path in paths.items():
                check(dev,weights,n,load_file(path))
