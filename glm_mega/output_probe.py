"""Measure KDA output projection with the same X and W and different Y layouts."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from .budget import PREFILL
from .front import Front, BF, H
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import describe
from .weights import Weights


def source_rows(root, n, stage_copy):
    if not stage_copy or (root/f"P{n}/ordered-0.safetensors").is_file():
        return n
    for k in reversed(PREFILL):
        if k < n and n % k == 0 and (root/f"P{k}/ordered-0.safetensors").is_file():
            return k
    raise FileNotFoundError(f"no ordered KDA source for P{n} in {root}")


def probe(dev, root, sizes, stage_copy=False):
    limit = max(sizes)
    sources = [source_rows(root, n, stage_copy) for n in sizes]
    longest = max(sources)
    with safe_open(root/f"P{longest}/ordered-0.safetensors", framework="pt") as f:
        tokens = f.get_tensor("input")
    front = Front(dev, Weights(), longest, 1, capture=True)
    front.kda(front.mhc(front.embed(tokens), "attn")[0])
    op = front.ops.pop()
    if front.labels.pop() != "0.o_proj" or op[4:8] != [2048, H, H, 2048]:
        raise ValueError("unexpected projection")
    variants = {}
    sentinel = -71.
    layouts = [("peer", True, H), ("local", False, H)]
    if stage_copy:
        layouts.append(("stage_copy", True, H))
    else:
        layouts.extend([("peer_strided", True, H+32), ("local_strided", False, H+32)])
    for name, peer, pitch in layouts:
        buf = dev.alloc((limit+2)*pitch*2, peer=peer)
        variants[name] = buf, pitch
    repeat_rows = max((n for n, k in zip(sizes, sources) if n != k), default=0)
    repeated = dev.alloc(repeat_rows*2048*2) if repeat_rows else None
    previous = None
    for n, k in zip(sizes, sources):
        if k != previous:
            with safe_open(root/f"P{k}/ordered-0.safetensors", framework="pt") as f:
                if not torch.equal(tokens[:k], f.get_tensor("input")):
                    raise ValueError("different prompt")
                events = json.loads(f.metadata()["record"])["events"]
            source = Batch(0, (Request(0, 1, 0, k, False, True),))
            front.freeze([source.graph])
            front.bind([source])
            execute([front])
            x = dev.get(op[1], (k, 2048))
            if describe(x) != events["0.0.kda"]:
                raise ValueError("KDA input differs from frozen reference")
            previous = k
        src = op[1]
        if n != k:
            src = dev.put(x.repeat(n//k, 1), repeated)
            print(f"P {n} repeated real KDA P{k} x{n//k} (projection only)", flush=True)
        elif stage_copy:
            print(f"P {n} real KDA P{k}", flush=True)
        b = Batch(0, (Request(0, 1, 0, n, False, True),))
        p = Program(dev)
        for name, (buf, pitch) in variants.items():
            dev.put(torch.full((n+2,pitch), sentinel, dtype=BF), buf)
            if name == "stage_copy":
                p.add(name, 38, variants["local"][0]+2*H, buf+2*H)
                continue
            cmd = op.copy()
            cmd[1], cmd[3], cmd[6] = src, buf+2*pitch, pitch
            p.ops.append(cmd)
            p.labels.append(name)
        p.freeze([b.graph])
        p.bind([b]*7)
        records = execute([p])[0]
        times = {}
        for name, (buf,pitch) in variants.items():
            y = dev.get(buf, (n+2,pitch))
            for i, block in enumerate(y[1:-1,:H].split(k)):
                if describe(block) != events["0.0.o_proj"]:
                    raise ValueError(f"P{n} {name} block {i} differs from P{k} reference")
            if (y[[0,-1]]!=sentinel).any() or (y[:,H:]!=sentinel).any():
                raise ValueError(f"{name} guard changed")
            times[name] = [r["ticks"][name]/50 for r in records]
        if stage_copy:
            times["local+stage_copy"] = [(r["ticks"]["local"]+r["ticks"]["stage_copy"])/50
                                         for r in records]
        for name, us in times.items():
            print("P", n, name, "first",us[0],"repeat",us[1:],"median",median(us[1:]),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--stage-copy", action="store_true",
                        help="compare direct and staged peer writes, repeating missing KDA inputs")
    parser.add_argument("--sizes",type=int,nargs="+")
    args = parser.parse_args()
    sizes = args.sizes or ([128,512,1024,2048,4096,8192] if args.stage_copy else [128,512,1024])
    with devices(args.library) as (device,):
        probe(device,args.root,sizes,args.stage_copy)
