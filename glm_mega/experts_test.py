"""Isolate grouped op 3 with real D1/P128 routes and expert weights.

Both INT8 inputs are deterministic fixtures. Run once for each --library.
Only the two independent projections are on the card. The CPU oracle uses
the original unpacked weights and libglm_int_mm.so from cpu/build.sh.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from .check_moe import _group
from .cube import pack
from .int_mm import int_mm
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare
from .weights import H, PREFIX, Weights


CASES = (
    # In 05f09efb these use 1, 4, 6 and 0 experts. Rotate 264 MiB of W.
    ("D1", 1, ((9, 1), (3, 1), (11, 1), (17, 1))),
    # Maximum per-expert M of 18, 113 and 66 covers both L1 cutoffs.
    ("P128", 128, ((9, 0), (3, 0), (9, 1))),
)
GUARD = -900000000


def prepare(dev, weights, banks, bank, ids, layer, rank):
    _, table, src, groups = _group(ids, rank)
    desc = dev.put(table)
    rng = torch.Generator().manual_seed(5300 + 100*layer + 10*rank + len(ids))
    if not banks or (groups and bank == len(banks)):
        banks.append((dev.alloc(72*H*H), dev.alloc(72*H*2048)))
    # A zero-hit call still receives valid weight and activation addresses.
    up, down = banks[bank] if groups else banks[0]
    h = len(src)
    key = f"L{layer}.r{rank}"
    digest = sha256(bytes(ids.contiguous().view(torch.uint8).flatten().tolist())).hexdigest()
    print(key, "ids", digest, "h", h, "u", len(groups), "tiles", int(table[0, 0]),
          "max_m", max((s.stop-s.start for s, _ in groups), default=0), flush=True)
    inputs = (
        torch.randint(-127, 128, (len(ids), H), dtype=torch.int8, generator=rng)[src],
        torch.randint(-127, 128, (h, 2048), dtype=torch.int8, generator=rng),
    )
    ops = []
    for label, names, ptr, x in (("up", ("gate", "up"), up, inputs[0]),
                                 ("down", ("down",), down, inputs[1])):
        k = x.shape[1]
        xp = dev.put(x) if h else dev.alloc(8*len(ids)*k, zero=True)
        # Include the would-be M16 padding and a guard row on both sides.
        capacity = ((h+15)//16)*16 if h else 8*len(ids)
        expected = torch.full((capacity+2, H), GUARD, dtype=torch.int32)
        for span, prefix in groups:
            expert = int(prefix.split(".")[2])
            base = f"{PREFIX}layers.{layer}.{prefix}"
            matrix = torch.cat([weights.get(base+name+"_proj.weight", rank, runtime=True)
                                for name in names])
            dev.put(pack(matrix), ptr+(expert-72*rank)*H*k)
            expected[1+span.start:1+span.stop] = int_mm(x[span], matrix.T)
        ops.append((key+"."+label, layer, xp, ptr, k, desc, expected))
    return ops


def run(dev, weights, banks, root, scenario, n, cases, repeats):
    decode = n == 1
    b = Batch(0, (Request(0, 1, 4096 if decode else 0, n, decode, not decode),))
    path = root/scenario/("ordered-1.safetensors" if decode else "ordered-0.safetensors")
    print("reference", path, flush=True)
    ops = []
    bank = 0
    with safe_open(path, framework="pt") as data:
        for layer, rank in cases:
            ids = data.get_tensor(f"{layer}.ids")
            if (ids.shape != (n, 8) or ids.dtype != torch.int32
                    or ids.min() < 0 or ids.max() >= 288 or (ids.sort().values.diff() == 0).any()):
                raise ValueError(f"invalid Top-8 input {scenario} L{layer}")
            ops.extend(prepare(dev, weights, banks, bank, ids, layer, rank))
            if (ids//72 == rank).any():
                bank += 1
    # Separate output allocations make skipped writes visible on every pass.
    # No host reads, guard initializations or new launches between passes.
    p = Program(dev)
    checks = []
    for sample in range(repeats+1):
        for name, layer, xp, wp, k, desc, expected in ops:
            out = dev.put(torch.full_like(expected, GUARD))
            tag = f"{sample}.{name}"
            p.add(tag, 3, xp, wp, out+H*4, k, H, H, k, desc)
            checks.append((tag, layer, out, expected))
    p.freeze([b.graph])
    p.bind([b])
    ticks = execute([p])[0][0]["ticks"]
    for tag, layer, out, expected in checks:
        compare(0, layer, scenario+"."+tag, expected, dev.get(out, expected.shape, expected.dtype))
    totals = [0]*(repeats+1)
    for name, *_ in ops:
        raw = [ticks[f"{sample}.{name}"] for sample in range(repeats+1)]
        totals = [x+y for x, y in zip(totals, raw)]
        print(scenario, name, "first_ticks", raw[0], "repeat_ticks", raw[1:],
              "repeat_median_us", median(raw[1:])/50)
    print(scenario, "INT32 exact, total first_us", totals[0]/50,
          "repeat_us", [t/50 for t in totals[1:]],
          "repeat_median_us", median(totals[1:])/50, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if os.environ.get("GLM_PHYSICAL", "").split() != ["8"]:
        raise RuntimeError("single development card required")
    print("library", args.library, sha256(args.library.read_bytes()).hexdigest(), flush=True)
    weights = Weights()
    with devices(args.library) as (dev,):
        banks = []
        for scenario, n, cases in CASES:
            run(dev, weights, banks, args.root, scenario, n, cases, args.repeats)


if __name__ == "__main__":
    main()
