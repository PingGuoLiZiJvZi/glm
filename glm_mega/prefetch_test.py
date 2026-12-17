"""Compare the KDA producer/projection chain in two single-card processes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .front import BF, Front
from .protocol import Batch, Boundary, Request
from .runtime import devices, execute
from .snapshot import compare, finite
from .weights import Weights


LAYERS = (0, 1, 2, 4)
GRAPHS = (1, 2, 4, 8)
CANARY = -437.


class Chain(Front):
    def __init__(self, dev):
        super().__init__(dev, Weights(), 8, 8, capture=True)
        self.guards = {}
        self.inputs = [dev.alloc(8 * width * size)
                       for width, size in ((4096, 2), (16384, 2), (4, 4), (16, 4))]
        for layer in LAYERS:
            self.layer = layer
            x, *_ = self.mhc(self.inputs, "attn")
            self.kda(x)
        if [op[0] for op in self.ops] != [11, 1, 1, 12, 1] * len(LAYERS):
            raise ValueError("unexpected KDA subgraph")
        main = [op for op in self.ops if op[0] == 1 and not op[9]]
        if (len({op[2] for op in main}) != 2 * len(LAYERS)
                or [(op[4], op[5]) for op in main] != [(4096, 6416), (2048, 4096)] * len(LAYERS)):
            raise ValueError("expected distinct packed weights for each projection")

    def scratch(self, name, width, dtype=BF, rows=None):
        if name not in ("qkvbfg", "attn"):
            return super().scratch(name, width, dtype, rows)
        size = (self.size + 2, width)
        addr = self.dev.alloc(size[0] * width * dtype.itemsize)
        self.guards[f"{self.layer}.{name}"] = addr, size
        return addr + width * dtype.itemsize

    def initialize(self, root, n):
        # Give every layer the same real boundary as its mHC input. This is
        # a fixed single-rank replay, without TP or intervening FFN work.
        graph = next(g for g in GRAPHS if g >= n)
        with safe_open(root / f"D{graph}/ordered-{graph}.safetensors",
                       framework="pt", device="cpu") as f:
            desc = json.loads(f.metadata()["record"])["batch"]
            if desc["row_map"] != list(range(graph)):
                raise ValueError("expected ordered decode rows")
            batch = Batch(n, tuple(Request(**r) for r in desc["requests"][:n]))
            if batch.mode != "decode" or batch.graph != graph or batch.n != n:
                raise ValueError("unexpected decode snapshot")
            b = Boundary.unpack([f.get_tensor(f"shard.{r}") for r in range(4)])
            for ptr, value in zip(self.inputs, (b.hidden, b.residual, b.post, b.comb)):
                self.dev.put(value[:n], ptr)
            for key, (ptr, shape, dtype) in self.state.items():
                value = f.get_tensor(f"0.{key}")
                if value.shape != (graph, *shape[1:]) or value.dtype != dtype:
                    raise ValueError(f"invalid KDA state {key}")
                self.dev.put(value[:n], ptr)
        for ptr, shape in self.guards.values():
            self.dev.put(torch.full(shape, CANARY, dtype=BF), ptr)
        for op in self.ops:
            op[31] = graph
        self.freeze([graph])
        return batch

    def results(self, n):
        for name, (ptr, shape) in self.guards.items():
            x = self.dev.get(ptr, shape)
            if (x[0] != CANARY).any() or (x[n + 1:] != CANARY).any():
                raise ValueError(f"D{n} write outside valid rows of {name}")
        values = self.read(n)
        for key, (ptr, shape, dtype) in self.state.items():
            values[key] = self.dev.get(ptr, (n, *shape[1:]), dtype)
        return values


def trial(p, root, n):
    batch = p.initialize(root, n)
    # A single resident sequence rotates 277 MB of projection weights per
    # iteration. State evolves identically in both processes from the snapshot.
    p.bind([batch] * 11)
    records = execute([p])[0]
    ticks = [r["ticks"] for r in records]
    if any(len(t) != len(p.ops) or sum(t.values()) != r["end"] - r["start"]
           for r, t in zip(records, ticks)):
        raise ValueError("incomplete trace")
    total = [sum(t.values()) / 50 for t in ticks]
    costs = {}
    for op in ("mhc", "qkvbfg", "forget_gate", "kda", "o_proj"):
        costs[op] = round(median(sum(v for k, v in t.items() if k.endswith("." + op))
                                 for t in ticks[1:]) / 50, 2)
    print(f"D{n}", "graph", batch.graph, "first_us", total[0],
          "repeat_us", total[1:], "median_us", median(total[1:]),
          "by_op_median_us", costs, flush=True)
    return {f"D{n}.{k}": v for k, v in p.results(n).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--save", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    digest = sha256(args.library.read_bytes()).hexdigest()
    print("library", args.library, digest, "rank 0 layers", LAYERS, flush=True)
    actual = {}
    with devices(args.library) as (dev,):
        p = Chain(dev)
        for n in (1, 2, 3, 4, 7, 8):
            actual.update(trial(p, args.root, n))
    if args.save:
        for key, value in actual.items():
            finite(key, value)
        save_file(actual, args.save, metadata={"library": digest})
        print("reference", args.save, len(actual), "tensors, guards intact")
    else:
        with safe_open(args.check, framework="pt", device="cpu") as f:
            print("reference library", f.metadata()["library"])
            if set(f.keys()) != set(actual):
                raise ValueError("reference tensor names differ")
            for key, value in actual.items():
                batch, layer, name = key.split(".", 2)
                compare(batch, layer, name, f.get_tensor(key), value)
        print("bit-exact", len(actual), "tensors including KDA states, guards intact")


if __name__ == "__main__":
    main()
