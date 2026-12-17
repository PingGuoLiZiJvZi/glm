"""Single-card A/B of six DSA layers from the same ordered decode or prompt snapshot."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from .dsa_overlap import overlap_dsa
from .front import BF, Front
from .protocol import Batch, Request
from .routed import Routed
from .runtime import Program, devices, execute
from .snapshot import describe
from .weights import EMBED, Weights


LAYERS = range(3, 24, 4)


def inputs(dev, weights, batch, ref, events):
    # Only the hash of attn.pre is stored. Use frozen TP outputs for every
    # residual update so no attention or FFN is required to recover it.
    p = Front(dev, weights, batch.n, batch.n, capture=True)
    hidden = weights[EMBED][ref.get_tensor("input").long()]
    state = (dev.put(hidden), 0, 0, 0)
    src = {}
    for layer in range(LAYERS[-1]+1):
        p.layer = layer
        for kind in ("attn", "ffn"):
            x, *carry = p.mhc(state, kind)
            if kind == "attn" and layer in LAYERS:
                src[layer] = x
                if layer == LAYERS[-1]:
                    break
            state = (dev.put(ref.get_tensor(f"{layer}.{kind}.output")), *carry)
    for op in p.ops:
        op[31] = batch.graph
    p.freeze([batch.graph])
    p.bind([batch])
    execute([p])
    for layer, ptr in src.items():
        if describe(dev.get(ptr, (batch.n, 4096))) != events[f"0.{layer}.attn.pre"]:
            raise ValueError(f"D{batch.n} incorrect mHC input to DSA {layer}")
    return src


class Layer(Routed):
    # Keep normal scratch reuse within a layer, including the token scales.
    def watch(self, name, ptr, width, dtype=BF):
        self.watches[f"{self.layer}.{name}"] = (ptr, width, dtype)
        return ptr

    def reset(self):
        for (_, shape, dtype), ptr in self.buffers.items():
            self.dev.put(torch.full(shape, -17, dtype=dtype), ptr)
        batch, table, kv, _, tails = self.caches[self.layer]
        self.dev.put(torch.zeros(self.slots, 3, 2, 128), tails)
        for slot, req in enumerate(batch.requests):
            page = int(table[slot, req.history//128])
            self.dev.put(torch.full((512,), -17, dtype=BF), kv+page*128*1024)


def trial(dev, weights, ref, n, rank):
    meta = json.loads(ref.metadata()["record"])
    b = meta["batch"]
    batch = Batch(**dict(b, requests=tuple(Request(**r) for r in b["requests"])))
    case = f"P{n}" if n>=128 else f"D{n}"
    if batch.n != n or batch.graph != n:
        raise ValueError("wrong batch size")
    if n>=128:
        if batch.mode != "prefill" or len(batch.requests)!=1 or batch.requests[0].history:
            raise ValueError("expected one fresh prompt")
    elif batch.mode != "decode" or any(r.history != 4096 for r in batch.requests):
        raise ValueError("expected decode rows with 4096 committed KV positions")
    events = meta["events"]
    src = inputs(dev, weights, batch, ref, events)
    layers, ops, labels, prefix = [], [], [], []
    for layer in LAYERS:
        p = Layer(dev, weights, n, len(batch.requests))
        p.layer, p.r = layer, rank
        # At 4096 -> 4097 the new position adds no pool, and the old tail is
        # empty. Only the append slot and tail are written on each repetition.
        initial = []
        for slot, req in enumerate(batch.requests):
            if not req.history:
                continue
            def fetch(field):
                return ref.get_tensor(f"{rank}.{layer}.{field}.{slot}")
            initial.append(dict(kv=fetch("kv")[:req.history], pools=fetch("pools"),
                                tail=torch.empty(0, 2, 128)))
        p.dsa(src[layer], batch, initial)
        if p.labels[9] != f"{layer}.indexer":
            raise ValueError("unexpected DSA prefix")
        prefix.extend(range(len(ops), len(ops)+10))
        layers.append(p)
        ops.extend(p.ops)
        labels.extend(p.labels)
    for op in ops:
        op[31] = batch.graph
    times = []
    for name, plan in (("serial", (ops, labels)), ("overlap", overlap_dsa(ops, labels))):
        graph = Program(dev)
        graph.ops, graph.labels = plan
        graph.freeze([batch.graph])
        graph.bind([batch]*7)
        for layer in layers:
            layer.reset()
        records = execute([graph])[0]
        costs, totals = [], []
        for rec in records:
            ticks = list(rec["ticks"].values())
            if len(ticks) != len(ops) or sum(ticks) != rec["end"]-rec["start"]:
                raise ValueError("incomplete DSA trace")
            costs.append(sum(ticks[i] for i in prefix)/50)
            totals.append(sum(ticks)/50)
        for layer in layers:
            for key, tensor in layer.read(n).items():
                if describe(tensor) != events[f"{rank}.{key}"]:
                    raise ValueError(f"{case} rank {rank} {name} incorrect {key}")
        times.append((median(costs[1:]), median(totals[1:])))
        print(f"{case} rank {rank} {name} exact", "prefix_us", costs, "dsa_us", totals,
              "repeat_medians_us", times[-1], flush=True)
    print(f"{case} saved_us prefix, DSA", [round(a-b, 2) for a, b in zip(*times)], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--sizes", nargs="+", type=int, choices=(1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512, 1024, 2048, 4096), default=[1])
    parser.add_argument("--rank", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    weights = Weights()
    with devices(args.library) as (dev,):
        for n in args.sizes:
            path=f"P{n}/ordered-0" if n>=128 else f"D{n}/ordered-{n}"
            with safe_open(args.root/(path+".safetensors"), framework="pt") as ref:
                trial(dev, weights, ref, n, args.rank)


if __name__ == "__main__":
    main()
