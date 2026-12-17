"""Compare op 25 with and without the published grouping table on one rank."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from .check_moe import _group
from .cube import pack
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare


I, FP, Q = torch.int32, torch.float32, torch.int8


def cases(root):
    for name, batch, layer, rank in (
        ("D1", 1, 11, 1), ("D2", 2, 3, 1), ("D4", 4, 3, 1),
        ("D8", 8, 3, 0), ("P128", 0, 3, 0), ("P128", 0, 9, 1),
    ):
        with safe_open(root / name / f"ordered-{batch}.safetensors", framework="pt") as f:
            ids = f.get_tensor(f"{layer}.ids")
        if ids.shape != (batch or 128, 8) or ids.dtype != I:
            raise ValueError(f"unexpected {name} IDs")
        yield f"{name}-L{layer}-r{rank}", ids, rank, True
    yield "all-local", torch.arange(216, 224, dtype=I).view(1, 8), 3, True
    yield "all-remote", torch.arange(8, dtype=I).view(1, 8), 3, False
    for h in (39, 40, 41):
        x = torch.arange(64, dtype=I)
        yield f"hits-{h}", torch.where(x < h, x, x + 72).view(8, 8), 0, False
    # All 72 experts, including one that crosses the 128-row block boundary.
    for n in (128, 129):
        x = torch.arange(n*8, dtype=I).view(n, 8) % 71
        x[:, 0] = 71
        yield f"hot-{n}", x, 0, False
    # 65,536 compact rows, 583 blocks and a final singleton at offset 65,535.
    counts = torch.tensor([8065]*8 + [897, 57] + [1]*62)
    x = torch.arange(216, 288, dtype=I).repeat_interleave(counts)
    yield "full-table", x.view(8, 8192).T.contiguous(), 3, False
    yield "empty-after-full", torch.arange(8, dtype=I).view(1, 8), 3, False


class Fixture:
    def __init__(self, dev):
        self.dev = dev
        self.rng = torch.Generator().manual_seed(10257)
        self.ids, self.hits = [dev.alloc(8192 * 8 * 4) for _ in range(2)]
        self.table = dev.alloc(640 * 4)
        self.counts = dev.alloc(40 * 72 * 4)
        self.channels = dev.put(torch.rand(72, 4096, generator=self.rng)*.003 + .0001)
        self.ab = self.accumulators(8 * 129)
        self.x = dev.put(torch.randint(-127, 128, (128, 512), dtype=Q, generator=self.rng))
        self.w = dev.put(pack(torch.randint(-127, 128, (4096, 512), dtype=Q, generator=self.rng)))
        self.y = dev.alloc(128 * 4096 * 4)

    def accumulators(self, count):
        # Limit host memory even for 1 GiB of INT32 accumulators. Each
        # compact row gets an independent token scale, including at wrap.
        data = torch.randint(-200000, 200001, (512, 4096), dtype=I, generator=self.rng)
        data[17].zero_()
        addr = self.dev.alloc(count * 4096 * 4)
        for row in range(0, count, len(data)):
            self.dev.put(data[:count-row], addr + row * 4096 * 4)
        return addr

    def trial(self, name, ids, rank, timed, repeats):
        n = len(ids)
        if ids.min() < 0 or ids.max() >= 288 or (ids.sort().values.diff() == 0).any():
            raise ValueError("invalid Top-8 IDs")
        hits, table, order, _ = _group(ids, rank)
        h, tiles = len(order), int(table[0, 0])
        if name == "full-table" and (h, tiles) != (65536, 583):
            raise ValueError("incorrect full-table fixture")
        if n <= 8:
            batch = Batch(0, tuple(Request(i, 1, 4096, 1, True, False) for i in range(n)))
        else:
            batch = Batch(0, (Request(0, 1, 0, n, False, True),))
        d = self.dev
        d.put(ids, self.ids)
        ab = self.ab if n <= 129 else self.accumulators(8*n)
        rounds = repeats+1 if timed else 1
        # Each repetition has independent output and in-place scale storage.
        # The two paths see identical scales, accumulators and shared weights.
        capacity = 8*n+2
        empty = torch.full((rounds, capacity, 2048), -128, dtype=Q)
        scales = torch.full((rounds, capacity, 8), -19., dtype=FP)
        scales[:, 1:h+1] = torch.rand(rounds, h, 1, generator=self.rng)*.025 + .0001
        out, scale = d.alloc(empty.nbytes), d.alloc(scales.nbytes)
        times = []
        for balanced in (False, True):
            d.put(empty, out)
            d.put(scales, scale)
            p = Program(d)
            p.add("group", 23, self.ids, self.hits, self.table, rank, self.counts)
            for i in range(rounds):
                if timed:
                    # Match overlap_moe's shared down -> expert activation join.
                    p.add(f"{i}.down", 3, self.x, self.w, self.y, 512, 4096, 4096, 512)
                    p.ops[-1][29] = 1
                row = i*capacity+1
                token = scale+row*32
                p.add(f"{i}.act", 25, self.ids, self.hits, rank, ab, self.channels,
                      token, out+row*2048, token, self.table if balanced else 0)
            p.freeze([batch.graph])
            p.bind([batch])
            r = execute([p])[0][0]
            ticks = r["ticks"]
            if len(ticks) != len(p.ops) or sum(ticks.values()) != r["end"]-r["start"]:
                raise ValueError("incomplete activation trace")
            times.append([(ticks[f"{i}.act"] + ticks.get(f"{i}.down", 0))/50
                          for i in range(rounds)])
            compare(0, 23, name+".table", table, d.get(self.table, table.shape, I))
            compare(0, 23, name+".hits", hits, d.get(self.hits, hits.shape, I))
            actual = {"activation": d.get(out, empty.shape, Q),
                      "scale": d.get(scale, scales.shape, FP)}
            if timed:
                actual["shared_down"] = d.get(self.y, (n, 4096), I)
            for key, guard in (("activation", empty), ("scale", scales)):
                y = actual[key]
                if (not torch.equal(y[:, :1], guard[:, :1])
                        or not torch.equal(y[:, h+1:], guard[:, h+1:])):
                    raise ValueError(f"{name} {key} guard overwritten")
            if (actual["activation"][:, 1:h+1] == -128).any():
                raise ValueError(f"{name} activation missing or out of range")
            if balanced:
                for key, value in actual.items():
                    compare(0, 25, name+"."+key, expected[key], value)
            else:
                expected = actual
        print(name, "rows", n, "hits", h, "tiles", tiles, "exact",
              "shared_down+act" if timed else "act", "legacy/balanced first_us",
              [v[0] for v in times], "repeat_median_us",
              [median(v[1:]) for v in times] if timed else [], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print("library", args.library, sha256(args.library.read_bytes()).hexdigest(), flush=True)
    with devices(args.library) as (dev,):
        fixture = Fixture(dev)
        for case in cases(args.root):
            fixture.trial(*case, args.repeats)


if __name__ == "__main__":
    main()
