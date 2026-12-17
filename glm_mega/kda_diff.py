"""Locate layer 0 rank 0 KDA order differences using the frozen real projections."""
import argparse
import ctypes
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import kda_order
from .check_kda import _reduce, _replay
from .device import mapping
from .snapshot import compare
from .weights import PREFIX, Weights


BF = torch.bfloat16
FP = torch.float32
T = 16


def difference(x, y):
    words = torch.int16 if x.dtype == BF else torch.int32
    mask = x.contiguous().view(words) != y.contiguous().view(words)
    count = int(mask.sum())
    if not count:
        return 0, None
    idx = torch.unravel_index(mask.byte().argmax(), mask.shape)
    return count, tuple(int(t) for t in idx)


def sources(root):
    previous = first = None
    for n in (512, 1024, 2048):
        data = load_file(root/f"block-real-{n}.safetensors")
        if previous is not None:
            for key in ("qkv", "forget", "gate", "serial.out", "chunk.out"):
                compare(n, 0, f"rank0.{key}.prefix", previous[key], data[key][:n//2])
            print(f"P{n} first {n//2} rows exact for all three inputs and both outputs")
        else:
            first = data
        count,idx = difference(data["serial.out"],data["chunk.out"])
        if idx != (11,1629):
            raise ValueError(f"unexpected P{n} output divergence at {idx}")
        print(f"P{n} BF16 differing words",count,"first",idx,
              *(float(data[key][idx]) for key in ("serial.out","chunk.out")),flush=True)
        previous = data
    return first


def serial_block(args, dtype):
    q,k,v,beta,decay,s0 = (x.to(dtype) for x in args)
    s = s0.clone()
    z,y = torch.empty_like(v),torch.empty_like(v)
    for i in range(T):
        s *= decay[i,:,None]
        z[i] = (v[i]-_reduce(s*k[i,:,None]))*beta[i,:,None]
        s += z[i,:,:,None]*k[i,:,None]
        y[i] = _reduce(s*q[i,:,None])
    return {"correction":z, "state_after_16":s, "raw":y}


def double_block(args):
    q,k,v,beta,decay,s = (x.double() for x in args)
    factors = kda_order._factors(q,k,v,beta,decay)
    ut,rz,rs,ly = (x[0] for x in kda_order._panels(factors,torch.eye(128,dtype=torch.float64)))
    zt = torch.bmm(torch.cat((s,ut),2),rz.transpose(1,2))[:,:,:T]
    sz = torch.cat((s,zt),2)
    state = torch.bmm(sz,rs.transpose(1,2))
    y = torch.bmm(ly,sz.transpose(1,2))[:,:T]
    return {"correction":zt.permute(2,0,1), "state_after_16":state, "raw":y.transpose(0,1)}


def normalize(y, gamma, gate, *, high=False):
    from .ordered import exp, sqrt, div
    # RMS consumes the state/query product *after* its BF16 cast.
    x = y.to(BF).to(torch.float64 if high else FP)
    var = _reduce(x.square(),rms_norm=True)/128
    if high:
        inv = torch.sqrt(var+1.e-5).reciprocal()
        weight = torch.sigmoid(gate.double())
    else:
        inv = sqrt(var+1.e-5).reciprocal()
        g = gate.float()
        weight = div(torch.ones_like(g), 1+exp(-g))
    return x*inv[...,None]*gamma*weight, inv


def report(key, versions, idx=None):
    fields = [x[key] for x in versions]
    count,first = difference(*fields[:2])
    if idx is None:
        idx = first
    if idx is None:
        print(key,"no FP32 difference in the first block")
        return
    print(key,"first-block differing words",count,"first",first,"at",idx,
          "FP32 serial/chunk and FP64 serial/chunk",*(float(x[idx]) for x in fields))
    if key in ("raw","normalized"):
        a,b = (x[idx].to(BF) for x in fields[:2])
        if a != b and torch.nextafter(a,b) == b:
            print(key,"adjacent BF16",float(a),float(b),"midpoint",(float(a)+float(b))/2)


def native(data):
    from .ordered import exp, sqrt, div
    from .recurrent import recurrent as original
    w = Weights()

    def att(key):
        return w.get(PREFIX+"layers.0.self_attn."+key,0,runtime=True)

    qkv = data["qkv"]
    n = len(qkv)
    x = qkv[:,:6144].reshape(n,3,16,128)
    gate = data["gate"].reshape(n,16,128)
    filt = torch.stack([att(c+"_conv1d.weight") for c in "qkv"]).view(3,16,128,4)
    gamma = att("o_norm.weight")
    captured = {}

    def save(key,start,value):
        if start==0 and key in ("zt","state","y"):
            captured[key] = value

    def both(q,k,v,beta,decay,s0):
        inputs = q,k,v,beta,decay,s0
        captured["inputs"] = tuple(t[:T] for t in inputs[:-1])+(s0,)
        state,old = original(*inputs)
        compare(n,0,"serial.state",data["serial.state"],state)
        captured["old"] = old
        return kda_order._run(*inputs,capture=save)

    _,state,new = _replay(x,qkv[:,6144:6160],data["forget"].view(n,16,128),gate,filt,
                           att("forget_gate.A_log").view(16,1),att("forget_gate.dt_bias").view(16,128),
                           gamma,torch.zeros_like(x[:3]),torch.zeros(16,128,128),
                           exp=exp,sqrt=sqrt,div=div,recur=both)
    compare(n,0,"chunk.state",data["chunk.state"],state)
    compare(n,0,"chunk.out",data["chunk.out"],new.to(BF).flatten(1))
    old,_ = normalize(captured["old"],gamma,gate)
    compare(n,0,"serial.out",data["serial.out"],old.to(BF).flatten(1))
    print("P512 both saved end states and gated BF16 outputs reproduced",flush=True)

    args = captured["inputs"]
    seq = serial_block(args,FP)
    compare(n,0,"serial.raw",captured["old"][:T],seq["raw"].to(BF))
    chunk = dict(correction=captured["zt"].cpu().permute(2,0,1),
                 state_after_16=captured["state"].cpu(),raw=captured["y"][:T])
    versions = seq,chunk,serial_block(args,torch.float64),double_block(args)
    for i,r in enumerate(versions):
        r["normalized"],r["inv"] = normalize(r["raw"],gamma,gate[:T],high=i>=2)
    for name,ref in (("serial",seq),("chunk",chunk)):
        compare(n,0,name+".post",data[name+".out"][:T],ref["normalized"].to(BF).flatten(1))
    for key in ("correction","raw","state_after_16"):
        report(key,versions)
    count,idx = difference(seq["raw"].to(BF),chunk["raw"].to(BF))
    print("before RMS first-block BF16 differences",count,"first",idx)
    row,head,channel = 11,1629//128,1629%128
    target = row,head,channel
    count,first = difference(seq["raw"][row,head].to(BF),chunk["raw"][row,head].to(BF))
    print("first final mismatch",target,"pre-RMS differing channels",count,"first",first)
    report("raw",versions,target)
    report("inv",versions,(row,head))
    report("normalized",versions,target)
    print("final BF16 serial/chunk and FP64 serial/chunk",
          *(float(r["normalized"][target].to(BF)) for r in versions),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    parser.add_argument("--root",type=Path,default=Path("/runs"))
    args = parser.parse_args()
    data = sources(args.root)
    if args.native:
        import torch_npu
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so")) not in ([8],[9]):
            raise ValueError("need one development device")
        native(data)


if __name__ == "__main__":
    main()
