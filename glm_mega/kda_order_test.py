"""Compare batched KDA against the standalone 128 x 128 FP32 panel replay."""
import argparse
import ctypes
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import load_file

from . import kda_order as order
from .check_kda import _reduce
from .device import mapping
from .snapshot import compare


def unpack(data):
    prep = data["prep"]
    n = len(prep)*16
    x = prep[:,:,:6144].view(-1,16,16,3,128).permute(0,2,3,1,4)
    q,k,v = x.contiguous().view(n,3,16,128).unbind(1)
    decay = prep[:,:,6144:8192].view(-1,16,16,128).transpose(1,2).reshape(n,16,128)
    beta = prep[:,0,8192:].reshape(n,16)
    return q,k,v,beta,decay,data["s0"]


def replay_scalar(inputs, idx, dtype):
    """One V row evolves independently, so replay its full K prefix."""
    t,h,d = idx
    q,k,v,beta,decay,s0 = inputs
    row = s0[h,d].to(dtype).clone()
    for i in range(t+1):
        key = k[i,h].to(dtype)
        row *= decay[i,h].to(dtype)
        z = beta[i,h].to(dtype) * (v[i,h,d].to(dtype) - _reduce(row*key))
        row += z*key
    return _reduce(row*q[t,h].to(dtype))


def first_difference(inputs, ref):
    state, y = order.serial(*inputs)
    expected = ref["y"].bfloat16()
    different = y.view(torch.int16) != expected.view(torch.int16)
    print("serial vs panel final state words",
          int((state.view(torch.int32)!=ref["state"][-1].view(torch.int32)).sum()),
          "BF16 words", int(different.sum()))
    if different.any():
        idx = tuple(int(z) for z in torch.unravel_index(different.byte().argmax(), y.shape))
        orig = replay_scalar(inputs, idx, torch.float32)
        gold = replay_scalar(inputs, idx, torch.float64)
        compare(0,0,"scalar serial BF16", y[idx].view(1), orig.bfloat16().view(1))
        print("first BF16 index",idx,"serial,panel",float(y[idx]),float(expected[idx]),
              "FP32 serial,FP32 panel,FP64 serial",
              float(orig),float(ref["y"][idx]),float(gold),flush=True)


def check(data,native):
    inputs = unpack(data)
    n = len(inputs[0])
    initial = inputs[-1].clone()
    captured = {"factors":[], "zt":[], "state":[], "y":[]}

    def capture(key, start, value):
        captured[key].append(value)

    begin = perf_counter()
    state,y = order._run(*inputs,native=native,capture=capture)
    print("rows",n,"batched", "NPU" if native else "CPU",
          "host_seconds",round(perf_counter()-begin,5),flush=True)
    compare(0,0,"initial",initial,inputs[-1])
    # Compare every coefficient, including the unexpanded diagonal.
    actual = torch.cat(captured["factors"]).view(-1,16,8576)
    diag,nw,ut,e,c,a = data["packed"].split((16384,2048,2048,2048,2048,256),-1)
    u = ut.unflatten(-1,(128,16)).transpose(-1,-2)
    r = e.unflatten(-1,(128,16)).transpose(-1,-2)
    uw = torch.cat((u,-nw.unflatten(-1,(16,128))),-1)
    ref = torch.cat((diag.unflatten(-1,(128,128)).diagonal(dim1=-2,dim2=-1),
                     uw.flatten(-2),r.flatten(-2),c,a),-1)
    compare(0,0,"coefficients",ref,actual)
    print("coefficients and initial state exact",flush=True)
    first_difference(inputs,data)
    for key in ("zt","state","y"):
        got = captured[key][0] if key=="y" else torch.stack(captured[key]).cpu()
        if native:
            compare(0,0,key,data[key],got)
        else:
            print(key,"CPU bmm vs native FP32 words",
                  int((data[key].view(torch.int32)!=got.view(torch.int32)).sum()))
    if native:
        compare(0,0,"state",data["state"][-1],state)
        compare(0,0,"output",data["y"].bfloat16(),y)
        print("native batched Zt, state, FP32 output and BF16 output exact",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native",action="store_true")
    parser.add_argument("--file",type=Path,default=Path("/runs/kda-aiv-1024.safetensors"))
    args = parser.parse_args()
    if args.native:
        import torch_npu
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so")) not in ([8],[9]):
            raise ValueError("need one development device")
    check(load_file(args.file),args.native)


if __name__ == "__main__":
    main()
