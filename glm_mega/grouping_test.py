"""Single-card op 23 replay. Use --library to time a saved build on the same IDs."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from .check_moe import _group
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare


I = torch.int32


def cases(path):
    with safe_open(path, framework="pt") as data:
        a, b = (data.get_tensor(f"{layer}.ids") for layer in (3, 9))
    for ids in (a, b):
        if (ids.shape != (128, 8) or ids.dtype != I or ids.min() < 0 or ids.max() >= 288
                or (ids.sort().values.diff() == 0).any()):
            raise ValueError("expected P128 Top-8 IDs")
    yield "decode", 3, a[:1], True
    for n in (63, 64, 65, 127):
        yield f"prefix-{n}", 1, b[:n], True
    for layer, rank, ids in ((3, 0, a), (3, 3, a), (9, 0, b), (9, 1, b)):
        yield f"P128-L{layer}", rank, ids, True
    yield "legacy-no-scratch", 1, b, False

    # The hot expert moves between slots, owns compact rows 7..135 and
    # crosses the 128-row tile boundary. The next batch has no local hits.
    pattern = torch.tensor([287, 0, 71, 72, 143, 144, 214, 215], dtype=I)
    hot = pattern[(torch.arange(129)[:, None] + torch.arange(8)) % 8]
    hot[0] = torch.tensor([287, 220, 217, 219, 218, 222, 216, 221], dtype=I)
    yield "hot", 3, hot, True
    yield "remote", 3, torch.arange(8, dtype=I).repeat(129, 1), True
    for n in (624, 625, 640, 641, 8192):
        yield f"repeat-{n}", 2, a.repeat(((n+127)//128, 1))[:n], True

    # Each expert occurs at most 8192 times. Fill by columns to avoid any
    # duplicate ID within a row. This reaches 65536 hits and 583 descriptors,
    # with a final singleton at compact row 65535.
    counts = torch.tensor([8065]*8 + [897, 57] + [1]*62)
    ids = torch.arange(216, 288, dtype=I).repeat_interleave(counts).view(8, 8192).T
    yield "full-table", 3, ids.contiguous(), True
    yield "zero-after-full", 3, torch.arange(8, dtype=I).repeat(8192, 1), True
    yield "reuse-prefix", 0, a[:64].flip(0), True


def run(dev, path, repeats):
    src = dev.alloc(8192*8*4)
    # Reuse all output buffers without clearing them between cases. Each
    # allocation has one extra 32-byte guard line at either end.
    expected_hits = torch.full((8194, 8), -511, dtype=I)
    expected_table = torch.full((82, 8), -223, dtype=I)
    scratch = torch.full((40*9+2, 8), -337, dtype=I)
    hits, table, work = (dev.put(x) for x in (expected_hits, expected_table, scratch))
    for step, (name, rank, ids, use_scratch) in enumerate(cases(path)):
        n = len(ids)
        batch = Batch(step, (Request(0, 1, 4096 if n == 1 else 0, n, n == 1, n != 1),))
        ref, desc, order, groups = _group(ids, rank)
        if name == "full-table" and (len(order), int(desc[0, 0])) != (65536, 583):
            raise ValueError("incorrect descriptor limit fixture")
        expected_hits[1:n+1] = ref
        expected_table[1:-1] = desc.view(-1, 8)
        dev.put(ids, src)
        p = Program(dev)
        p.add("group", 23, src, hits+32, table+32, rank, work+32 if use_scratch else 0)
        p.freeze([batch.graph])
        p.bind([batch])
        times = []
        active = min(40, (n+15)//16) if use_scratch and n >= 64 else 0
        for _ in range(repeats):
            report = execute([p])[0][0]
            times.append(report["ticks"]["group"])
            for field, ptr, expected in (("hits", hits, expected_hits), ("table", table, expected_table)):
                compare(step, 23, name+"."+field, expected, dev.get(ptr, expected.shape, I))
            now = dev.get(work, scratch.shape, I)
            compare(step, 23, name+".prefix", scratch[:1], now[:1])
            tail = 1 + active*9
            compare(step, 23, name+".suffix", scratch[tail:], now[tail:])
            scratch = now
        compare(step, 23, name+".ids", ids, dev.get(src, ids.shape, I))
        print(name, "rank", rank, "rows", n, "experts", len(groups), "hits", len(order),
              "tiles", int(desc[0, 0]), "ticks", times, "median_us", median(times)/50,
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--input", type=Path, default=Path("/runs/P128/ordered-0.safetensors"))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if os.environ.get("GLM_PHYSICAL", "").split() != ["8"]:
        raise RuntimeError("single development card required")
    print("library", args.library, sha256(args.library.read_bytes()).hexdigest(), "input", args.input)
    with devices(args.library) as (dev,):
        run(dev, args.input, args.repeats)


if __name__ == "__main__":
    main()
