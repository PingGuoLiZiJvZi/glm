"""Measure cold descriptor reads across four real D1 MoE groups on one card."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch

from .routed import Routed
from .runtime import Program, devices, execute
from .snapshot import describe, read
from .weights import Weights


LAYERS = (3, 8, 12, 17)
RANK = 1
COPIES = 11
# Name in the CPU reference, workspace name, width, dtype.
FIELDS = (("merged", "ffn", 4096, torch.bfloat16),
          ("ids", "ids", 8, torch.int32),
          ("prob", "prob", 8, torch.float32),
          ("hits", "hits", 8, torch.int32),
          ("table", "table", 640, torch.int32))


def trial(dev, weights, source):
    batch, tensors, meta = source
    if batch.graph != 1 or batch.n != 1 or batch.requests[0].history != 4096:
        raise ValueError("expected D1 snapshot with history 4096")
    events = meta["events"]
    prefix = lambda layer: f"{RANK}.{layer}."
    hits = [events[prefix(layer)+"expert_up"][0][0] for layer in LAYERS]
    if hits != [4, 1, 3, 0]:
        raise ValueError(f"D1 routes changed: {hits}")
    base = Routed(dev, weights, 1, 1)
    base.r = RANK
    for layer in LAYERS:
        base.layer = layer
        base.moe(dev.put(tensors[f"{layer}.ffn.pre"]))
    width = len(base.ops)
    if width != 52 or any(op[31] for op in base.ops):
        raise ValueError("unexpected MoE graph")

    # Give each result its own destination. Intermediate projection buffers
    # and all four sets of weights remain shared across the unrolled samples.
    n = COPIES * len(LAYERS)
    outputs = {key: dev.put(torch.full((n, 1, size), -1024, dtype=dtype))
               for key, _, size, dtype in FIELDS}
    p = Program(dev)
    for i in range(n):
        sample, j = divmod(i, len(LAYERS))
        replacement = {base.buffers[name, (1, size), dtype]:
                       outputs[key]+i*size*dtype.itemsize
                       for key, name, size, dtype in FIELDS}
        for k in range(j*13, (j+1)*13):
            op = [replacement.get(value, value) for value in base.ops[k]]
            op[31] = batch.graph
            p.ops.append(op)
            p.labels.append(f"{sample}.{base.labels[k]}")
    p.freeze([1])
    p.bind([batch])
    trace = execute([p])[0][0]
    ticks = list(trace["ticks"].values())
    if len(ticks) != COPIES*width or sum(ticks) != trace["end"]-trace["start"]:
        raise ValueError("incomplete descriptor trace")
    for key, _, size, dtype in FIELDS:
        values = dev.get(outputs[key], (n, 1, size), dtype)
        for i, value in enumerate(values):
            sample, j = divmod(i, len(LAYERS))
            name = prefix(LAYERS[j])+key
            if describe(value) != events[name]:
                raise ValueError(f"sample {sample} incorrect {name}")
    totals = [sum(ticks[k:k+width]) for k in range(0, len(ticks), width)]
    mid = median(totals[1:])/50
    print("D1 exact rank", RANK, "layers", LAYERS, "hits", hits,
          "commands", len(ticks), "bytes", len(ticks)*256,
          "first_us", totals[0]/50, "repeat_us", [v/50 for v in totals[1:]],
          "median_us", mid, "us_per_command", round(mid/width, 4), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    args = parser.parse_args()
    print("library", args.library, sha256(args.library.read_bytes()).hexdigest(), flush=True)
    source = read(Path("/runs/D1/ordered-1.safetensors"))
    weights = Weights()
    with devices(args.library) as (dev,):
        trial(dev, weights, source)


if __name__ == "__main__":
    main()
