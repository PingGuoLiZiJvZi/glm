"""D1 shared gate/up plus route, grouping and gather, with and without op39."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from .check_moe import _group
from .cube import pack
from .protocol import Batch, Request
from .reference import dynamic
from .route_fusion import fuse_route
from .runtime import Program, devices, execute
from .snapshot import describe
from .weights import PREFIX, Weights


I, F = torch.int32, torch.float32
FIELDS = dict(ids=(1, 8, I), prob=(1, 8, F), hits=(1, 8, I), table=(1, 640, I),
              expert_q=(8, 4096, torch.int8), expert_scale=(8, 8, F))


class Outputs:
    def __init__(self, dev, *, gate=False):
        self.dev = dev
        self.guard, self.addr = {}, {}
        fields = dict(FIELDS)
        if gate:
            fields["gate_up"] = 1, 1024, I
        for key, (rows, width, dtype) in fields.items():
            guard = torch.full((rows+2, width), -103, dtype=dtype)
            self.guard[key] = guard
            self.addr[key] = dev.alloc(guard.nbytes)+guard[0].nbytes

    def clear(self):
        for k, t in self.guard.items():
            self.dev.put(t, self.addr[k]-t[0].nbytes)

    def check(self, label, expected):
        for k, t in self.guard.items():
            value = self.dev.get(self.addr[k]-t[0].nbytes, t.shape, t.dtype)
            rows = expected[k][0][0]
            x = value[1:1+rows]
            if k == "expert_scale":
                if not torch.equal(x, x[:, :1].expand_as(x)):
                    raise ValueError(f"{label} scale padding")
                x = x[:, :1]
            if describe(x) != expected[k]:
                raise ValueError(f"{label} incorrect {k}")
            if (value[0] != -103).any() or (value[1+rows:] != -103).any():
                raise ValueError(f"{label} {k} guard or inactive rows")


def real(dev, weights, ref, rank):
    meta = json.loads(ref.metadata()["record"])
    b = meta["batch"]
    batch = Batch(**dict(b, requests=tuple(Request(**r) for r in b["requests"])))
    if batch.graph != 1 or batch.requests[0].history != 4096:
        raise ValueError("expected D1, history 4096")
    p = Program(dev)
    outputs = []
    for layer in range(3, 24):
        def weight(key):
            return weights.get(f"{PREFIX}layers.{layer}.mlp.{key}", rank, runtime=True)

        def event(key):
            return meta["events"][f"{rank}.{layer}.{key}"]

        router = ref.get_tensor(f"{layer}.router")
        q, scale = dynamic(ref.get_tensor(f"{layer}.ffn.pre"))
        if any(describe(t) != event(k) for k, t in
               (("router", router), ("quant", q), ("scale", scale))):
            raise ValueError(f"D1 unexpected route inputs at layer {layer}")
        pair = torch.cat([weight(f"shared_experts.{k}_proj.weight") for k in ("gate", "up")])
        buf = Outputs(dev, gate=True)
        addr = buf.addr
        outputs.append((buf, {k: event(k) for k in addr}))
        qptr = dev.put(q)
        p.add(f"{layer}.gate_up.gate_up_overlap", 3, qptr, dev.put(pack(pair)),
              addr["gate_up"], 4096, 1024, 1024, 4096)
        p.ops[-1][29] = 3
        p.add(f"{layer}.top8.gate_up_overlap", 22, dev.put(router),
              dev.put(weight("gate.e_score_correction_bias")), addr["ids"], addr["prob"])
        p.add(f"{layer}.group.gate_up_overlap", 23, addr["ids"], addr["hits"], addr["table"], rank)
        p.add(f"{layer}.gather.gate_up_overlap", 24, addr["hits"], qptr,
              dev.put(scale.expand(1, 8)), addr["expert_q"], addr["expert_scale"])
    for op in p.ops:
        op[31] = 1
    plans = (p.ops, p.labels), fuse_route(p.ops, p.labels)
    if len(plans[1][0]) != 42:
        raise ValueError("unexpected fused command count")
    medians = []
    for mode, (p.ops, p.labels) in zip(("original", "fused"), plans):
        for buf, _ in outputs:
            buf.clear()
        p.freeze([1])
        p.bind([batch]*7)
        traces = execute([p])[0]
        times = [(r["end"]-r["start"])/50 for r in traces]
        for layer, (buf, expected) in enumerate(outputs, 3):
            buf.check(f"{mode} L{layer}", expected)
        medians.append(median(times[1:]))
        print(f"D1 rank {rank} 21 layers {mode} exact", "first_us", times[0],
              "repeat_us", times[1:], "median_us", medians[-1], flush=True)
    print("saved_us", round(medians[0]-medians[1], 2), flush=True)
    return batch


def ties(dev, batch):
    out = Outputs(dev)
    a = out.addr
    logits = dev.put(torch.zeros(1, 288))
    q = torch.arange(4096).to(torch.int8).view(1, -1)
    scale = torch.full((1, 8), 0.25)
    qp, sp = dev.put(q), dev.put(scale)
    for rank, high in ((3, [287, 216, 258, 257, 256, 271, 227, 229]),
                       (3, []), (0, []), (1, [143, 0, 72, 144, 287, 256, 75, 77, 78])):
        bias = torch.zeros(1, 288)
        if high:
            bias[0, high] = 1
            bias[0, high[0]] = 2
        ids = bias.argsort(dim=1, descending=True, stable=True)[:, :8].int()
        hits, table, order, _ = _group(ids, rank)
        # Equal zero logits give exactly 1/2 before bias and 2.5/8 after
        # normalization, including any tie at the eighth position.
        expected = dict(ids=ids, prob=torch.full((1, 8), 2.5/8), hits=hits, table=table,
                        expert_q=q[order], expert_scale=scale[order, :1])
        out.clear()
        p = Program(dev)
        p.add("route_one", 39, logits, dev.put(bias), a["ids"], a["prob"], a["hits"],
              a["table"], rank, qp, sp, a["expert_q"], a["expert_scale"])
        p.freeze([1])
        p.bind([batch])
        execute([p])
        out.check(f"ties rank {rank} hits {len(order)}", {k: describe(v) for k,v in expected.items()})
    print("Ties, 8/0/partial hits, table and guards exact.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=range(4), default=1)
    args = parser.parse_args()
    with safe_open("/runs/D1/ordered-1.safetensors", framework="pt") as ref:
        weights = Weights()
        with devices(args.library) as (dev,):
            batch = real(dev, weights, ref, args.rank)
            ties(dev, batch)


if __name__ == "__main__":
    main()
