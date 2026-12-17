"""Time the layer-0 T8 recurrence and two-head producer on one development rank.

Generate the private source tree with python3 build/kda_probe/prepare.py.
Build its device subdirectory in build/kda_probe/out, then run
./dev.sh python3 -m glm_mega.kda_probe
"""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from .budget import PREFILL
from .front import Front
from .protocol import Batch, Request
from .runtime import devices, execute
from .snapshot import compare, describe
from .weights import Weights


def trial(d, weights, x, events, samples):
    n = len(x)
    batch = Batch(0, (Request(0, 1, 0, n, False, True),))
    p = Front(d, weights, n, 1, capture=True)
    p.kda(d.put(x))
    template = p.ops[-2]
    if template[0] != 12 or any(template[11:16]):
        raise ValueError("unexpected KDA descriptor")
    del p.ops[-2:], p.labels[-2:]  # retain only the shared projections
    packed = [d.alloc(n*16*528*4) for _ in range(2)]
    conv_shape, vk_shape = p.state["0.conv"][1], p.state["0.vk"][1]
    cases = []

    def append(label, mode, *, prev=0, raw=0, target=1, src=0):
        op = template.copy()
        if mode in (0,1,3,5):
            op[8] = d.alloc(conv_shape.numel()*2, zero=True)
        if mode in (0,2,4,5):
            op[9] = d.alloc(vk_shape.numel()*4, zero=True)
            op[10] = d.alloc(n*2048*2)
        if raw:
            op[10] = raw
        timer = d.alloc(32*128, zero=True) if mode == 2 else 0
        op[11:16] = [mode, packed[target], packed[src], prev, timer]
        p.ops.append(op)
        p.labels.append(label)
        return op

    setup = append("setup", 1, target=0)
    for i in range(samples):
        full = append(f"full.{i}", 0)
        timed = append(f"timed.{i}", 2)
        producer = append(f"producer.{i}", 3, prev=timed[10])
        separate = append(f"consumer.{i}", 4, src=1)
        # Read the immutable first buffer, write the second, normalize the
        # preceding independent output. No worker reads a live DMA destination.
        both = append(f"overlap.{i}", 5, prev=separate[10])
        append(f"finish.{i}", 6, raw=both[10])
        cases.append((full, timed, producer, separate, both))
    for op in p.ops:
        op[31] = batch.graph
    p.freeze([batch.graph])
    p.bind([batch])
    ticks = execute([p])[0][0]["ticks"]

    def tensors(op):
        return {"conv":d.get(op[8], conv_shape),
                "vk":d.get(op[9], vk_shape, torch.float32),
                "kda":d.get(op[10], (n,2048))}

    ref = tensors(cases[0][0])
    if n == 128:
        for name in ("qkvbfg", "forget", "gate"):
            addr, width, dtype = p.watches[f"0.{name}"]
            ref[name] = d.get(addr, (n,width), dtype)
        for name, value in ref.items():
            if describe(value) != events["0.0."+name]:
                raise ValueError(f"ordered P128 {name} differs")
    compare(0, 0, "setup.conv", ref["conv"], d.get(setup[8],conv_shape))
    compare(0, 0, "T8 prepared data", d.get(packed[0], (16,n//8,4224), torch.float32),
            d.get(packed[1], (16,n//8,4224), torch.float32))
    times = {name:[] for name in ("full","consumer","producer","overlap",
                                  "timed","chain_slowest","chain_median")}
    for i, (full, timed, producer, separate, both) in enumerate(cases):
        stamp = d.get(timed[15], (32,16), torch.int64)
        core = stamp[:,0].tolist()
        if min(core)<=0 or max(core)>ticks[f"timed.{i}"] or not (stamp[:,1]==n//8).all():
            raise ValueError("invalid T8 intervals, check the isolated probe build")
        times["chain_slowest"].append(max(core)/50)
        times["chain_median"].append(median(core)/50)
        for mode in ("full","consumer","producer","overlap","timed"):
            times[mode].append(ticks[f"{mode}.{i}"]/50)
        for mode, op in (("full", full), ("overlap", both), ("timed", timed),
                         ("consumer", separate)):
            for field, index in (("conv",8),("vk",9),("kda",10)):
                if field == "conv" and mode == "consumer":
                    continue
                addr = producer[8] if field == "conv" and mode == "timed" else op[index]
                expected = ref[field]
                compare(i, 0, f"{mode}.{field}", expected, d.get(addr, expected.shape, expected.dtype))
    warm = {k:median(v[1:]) for k,v in times.items()}
    print(json.dumps(dict(rows=n, source="P128" if n==128 else "repeated P128 input",
                          checked="conv, vk, kda, prepared", samples=samples,
                          us=times, warm_median_us=warm,
                          warm_us_per_row={k:v/n for k,v in warm.items()})), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/kda_probe/out/libglm_mega.so"))
    parser.add_argument("--rows", type=int, choices=PREFILL, nargs="+", default=[128,512])
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if not 2 <= args.samples <= 10:
        parser.error("need a first run and 1 to 9 warmed samples")
    with safe_open("/runs/P128/projection.safetensors", framework="pt") as f:
        x = f.get_tensor("0.attn.pre")
    with safe_open("/runs/P128/ordered-0.safetensors", framework="pt") as f:
        events = json.loads(f.metadata()["record"])["events"]
    if describe(x) != events["0.0.attn.pre"]:
        raise ValueError("input differs from ordered P128")
    weights = Weights()
    with devices(args.library) as (d,):
        for n in args.rows:
            trial(d, weights, x.repeat(n//128, 1), events, args.samples)


if __name__ == "__main__":
    main()
