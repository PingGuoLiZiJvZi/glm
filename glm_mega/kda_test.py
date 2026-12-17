"""Isolate op 12 on real layer 0 P128 input and a repeated two-block input."""
import argparse
import json
from pathlib import Path
from statistics import median

from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .front import Front
from .protocol import Batch, Request
from .runtime import devices, execute
from .snapshot import compare, describe
from .weights import Weights


def trial(d, w, x):
    n = len(x)
    batch = Batch(0, (Request(0, 1, 0, n, False, True),))
    p = Front(d, w, batch.graph, 1, capture=True)
    p.kda(d.put(x))
    op = p.ops[-2]
    if op[0] != 12:
        raise ValueError("unexpected KDA program")
    # Each op consumes the same projections, with independent state and output.
    for i in range(1, 5):
        repeat = op.copy()
        for index, name in enumerate(("0.conv", "0.vk"), 8):
            _, shape, dtype = p.state[name]
            repeat[index] = d.alloc(shape.numel()*dtype.itemsize, zero=True)
        repeat[10] = d.alloc(n*2048*2)
        p.ops.insert(-1, repeat)
        p.labels.insert(-1, f"0.kda.{i}")
    for command in p.ops:
        command[31] = batch.graph
    p.freeze([batch.graph])
    p.bind([batch])
    report = execute([p])[0][0]
    us = [t/50 for k,t in report["ticks"].items() if k.startswith("0.kda")]
    out = p.read(n)
    out.update({k:d.get(*args) for k,args in p.state.items()})
    for repeat in p.ops[-5:-1]:
        for index, name in enumerate(("0.conv", "0.vk", "0.kda"), 8):
            ref = out[name]
            compare(0, 0, name, ref, d.get(repeat[index], ref.shape, ref.dtype))
    print("op12 rows", n, "us", us, "warm median us", median(us[1:]), flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--file", type=Path, default=Path("/runs/bench-kda.safetensors"))
    args = parser.parse_args()
    with safe_open("/runs/P128/projection.safetensors", framework="pt") as f:
        x = f.get_tensor("0.attn.pre")
    with safe_open("/runs/P128/ordered-0.safetensors", framework="pt") as f:
        events = json.loads(f.metadata()["record"])["events"]
    if describe(x) != events["0.0.attn.pre"]:
        raise ValueError("input differs from ordered P128")
    w = Weights()
    data = {} if args.before else load_file(args.file)
    with devices(args.before or args.after) as (d,):
        for source in (x, x[:21], x.repeat(2, 1)):
            for name, value in trial(d, w, source).items():
                key = f"{len(source)}.{name}"
                if len(source) == 128 and describe(value) != events["0."+name]:
                    raise ValueError(f"{name} differs from ordered P128")
                if args.before:
                    data[key] = value
                else:
                    compare(0, 0, key, data[key], value)
    if args.before:
        save_file(data, args.file)
    print("Ordered P128 hashes exact.", "Baseline saved." if args.before else "All sizes exact.")


if __name__ == "__main__":
    main()
