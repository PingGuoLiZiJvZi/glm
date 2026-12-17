"""Ascend native BF16 matmul vs device panels, using the very same inputs."""
import argparse
import ctypes
from pathlib import Path

import torch
from safetensors.torch import load_file

from .device import mapping
from .reference import project
from .snapshot import compare
from .weights import Weights, PREFIX


def compare_matmul(weights, vals, layer, rank):
    def weight(key):
        return weights.get(f"{PREFIX}layers.{layer}.self_attn.{key}.weight", rank)

    mats = torch.cat([weight(k+"_proj") for k in ("q","k","v","b","forget_gate.f_a","g_a")])
    tasks = (("qkvbfg", vals["attn.pre"], mats),
             ("forget", vals["qkvbfg"][:,6160:6288], weight("forget_gate.f_b_proj")),
             ("gate", vals["qkvbfg"][:,6288:], weight("g_b_proj")),
             ("o_proj", vals["kda"], weight("o_proj")))
    for key, x, w in tasks:
        actual = vals[key]
        expected = torch.nn.functional.linear(x.contiguous().npu(),w.contiguous().npu()).cpu()
        cpu = project(x,w)
        d = (cpu != actual).nonzero()
        print(key,"CPU differences",len(d),"native differences",int((expected!=actual).sum()))
        if len(d):
            i,j = d[0]
            print("first",int(i),int(j),"CPU",cpu[i,j].item(),"device",actual[i,j].item(),
                  "FP64 dot",x[i].double().dot(w[j].double()).item())
        compare("native",layer,key,expected,actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    import torch_npu
    acl = ctypes.CDLL("libascendcl.so")
    if torch.npu.device_count()!=1:
        raise ValueError("one development NPU required")
    torch.npu.set_device(0)
    print("native rank mapping",mapping(acl))
    compare_matmul(Weights(),load_file(args.path),0,0)


if __name__ == "__main__":
    main()
