"""G7 isolation on rank 0. Capture once, replay in a new process with --verify.

Use layer 3 or 24 expert weights. The router logits, zero correction bias and shared
branch outputs are fixtures. Real routing and TP4 reduction are separate tests.
"""
import argparse
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path

import torch
from safetensors import safe_open

from .check_moe import _group
from .cube import pack
from .device import mapping
from safetensors.torch import save_file
from .ordered import div, exp
from .protocol import Batch, Request
from .reference import BF, dynamic
from .runtime import Program, devices, execute
from .snapshot import compare
from .weights import H, MODEL, PREFIX


I8, I32, FP = torch.int8, torch.int32, torch.float32
LOCAL = (71, 2, 0, 6, 3, 5, 4, 1)
REMOTE = (72, 287, 143, 144, 215, 216, 73, 286)
CASES = (
    Batch(0, (Request(0, 1, 0, 129, False, True),)),
    Batch(1, (Request(0, 1, 129, 1, True, False),)),
    Batch(2, (Request(0, 1, 130, 1, True, False),)),
)


def fixture(batch):
    rng = torch.Generator().manual_seed(7781 + batch.batch_id)
    x = torch.randn(batch.n, H, generator=rng).to(BF)
    shared = (torch.randn(batch.n, H, generator=rng) / 32).to(BF)
    q, scale = dynamic(x)
    # Expert 71 starts at compact row 7, spans 128+1 and visits every
    # Top-8 slot. One row also sends all eight choices to the same rank.
    ids = torch.tensor(REMOTE if batch.batch_id == 1 else LOCAL).repeat(batch.n, 1)
    if batch.n > 1:
        hot = torch.tensor((71, *REMOTE[1:]))
        ids[1:] = hot[(torch.arange(batch.n-1)[:, None] + torch.arange(8)) % 8]
    logits = torch.full((batch.n, 288), -8.)
    logits.scatter_(1, ids, torch.linspace(2., -1.5, 8).expand(batch.n, -1))
    return logits, q, scale, shared, ids


def local_weights(layer):
    """Read just the eight experts from the same checkpoint as the full run."""
    index = json.loads((MODEL / "quant_model_weights.safetensors.index.json").read_bytes())
    files, tensors = {}, {}
    for expert in LOCAL:
        for part in ("gate", "up", "down"):
            base = f"{PREFIX}layers.{layer}.mlp.experts.{expert}.{part}_proj.weight"
            for key in (base, base + "_scale"):
                path = MODEL / index["weight_map"][key]
                if path not in files:
                    files[path] = safe_open(path, framework="pt")
                tensors[key] = files[path].get_tensor(key)
    return tensors


def projection(weights, prefix, names, layer):
    keys = [f"{PREFIX}layers.{layer}.{prefix}{name}_proj.weight" for name in names]
    matrix = torch.cat([weights[k] for k in keys])
    scales = torch.cat([weights[k + "_scale"] for k in keys])
    if (matrix.dtype != I8 or matrix.shape != (H, H if len(names) == 2 else 2048)
            or scales.dtype != FP or scales.shape != (H, 1)):
        raise ValueError(f"unexpected expert projection {keys}")
    return matrix, scales


def upload(dev, weights, names, k, layer):
    # Preserve real offsets up to the rank boundary, only load the eight
    # selected matrices. An unexpected route fails the exact ID check.
    matrices = dev.alloc(72 * H * k)
    channels = dev.alloc(72 * H * 4)
    for expert in LOCAL:
        matrix, scales = projection(weights, f"mlp.experts.{expert}.", names, layer)
        dev.put(pack(matrix), matrices + expert * H * k)
        dev.put(scales, channels + expert * H * 4)
    return matrices, channels


def run(dev, weights, layer=3):
    size = max(b.graph for b in CASES)
    rows = {}
    compact = {}

    def buf(name, width, dtype, *, grouped=False):
        capacity = 8 * size if grouped else size
        ptr = dev.alloc(capacity * width * dtype.itemsize, zero=True)
        (compact if grouped else rows)[name] = ptr, width, dtype
        return ptr

    logits, q, scale = dev.alloc(size*288*4), dev.alloc(size*H), dev.alloc(size*8*4)
    shared = dev.alloc(size*H*2)
    ids, prob, hits = buf("ids", 8, I32), buf("prob", 8, FP), buf("hits", 8, I32)
    table = dev.alloc(640*4)
    gq = buf("expert_q", H, I8, grouped=True)
    a = buf("expert_activation", 2048, I8, grouped=True)
    # The non-capture path overwrites the gathered scale and up accumulator.
    t = buf("expert_down_scale", 8, FP, grouped=True)
    z = buf("expert_down", H, I32, grouped=True)
    y = buf("merged", H, BF)
    up, up_scale = upload(dev, weights, ("gate", "up"), H, layer)
    down, down_scale = upload(dev, weights, ("down",), 2048, layer)
    p = Program(dev)
    bias = dev.put(torch.zeros(288))
    p.add("top8", 22, logits, bias, ids, prob)
    p.add("group", 23, ids, hits, table, 0, dev.alloc(40 * 72 * 4))
    p.add("gather", 24, hits, q, scale, gq, t)
    p.add("expert_up", 3, gq, up, z, H, H, H, H, table)
    p.add("expert_act", 25, ids, hits, 0, z, up_scale, t, a, t)
    p.add("expert_down", 3, a, down, z, 2048, H, H, 2048, table)
    p.add("combine", 26, ids, hits, 0, prob, z, down_scale, t, shared, y)
    if layer == 24:
        p.ops[4][9] = table
    p.freeze([b.graph for b in CASES])
    if layer == 24:
        # The short PP1 graph fuses route/gather and overlaps the shared
        # dequantization with expert down. Both cases reuse the hot table.
        short = Program(dev)
        short.add("route", 39, logits, bias, ids, prob, hits, table, 0, q, scale, gq, t)
        short.ops.extend(op.copy() for op in p.ops[3:6])
        short.labels.extend(p.labels[3:6])
        short.ops[-1][29] = 1
        acc, channel = dev.alloc(H*4), dev.alloc(H*4)
        short.add("combine_live", 47, ids, hits, 0, prob, z, down_scale, t, shared, y,
                  acc, channel, dev.put(torch.ones(8)))
        short.freeze([1])

    values, previous = {}, {}
    for batch in CASES:
        b = batch.batch_id
        scores, xq, s, branch, expected_ids = fixture(batch)
        h = int((expected_ids < 72).sum())
        dev.put(scores, logits)
        dev.put(xq, q)
        dev.put(s.expand(-1, 8), scale)
        dev.put(branch, shared)
        if not h:
            # Re-running stale Cube tiles on unchanged inputs could write
            # identical results. Poison the accumulator but keep the old table.
            previous["expert_down"].fill_(-123456789)
            dev.put(previous["expert_down"], z)
        plan = p
        if layer == 24 and batch.mode == "decode":
            # Factor the fixed shared output exactly into an integer, a
            # channel magnitude and a unit row scale.
            dev.put(branch.sign().int(), acc)
            dev.put(branch.abs().float(), channel)
            plan = short
        plan.bind([batch])
        print("isolated group", execute([plan]), flush=True)
        values[f"{b}.table"] = dev.get(table, (1, 640), I32)
        for name, (ptr, width, dtype) in (rows | compact).items():
            cap, live = (8*size, h) if name in compact else (size, batch.n)
            result = dev.get(ptr, (cap, width), dtype)
            padding = previous[name][live:] if name in previous else torch.zeros_like(result[live:])
            compare(b, layer, name + " untouched rows", padding, result[live:])
            if live:
                values[f"{b}.{name}"] = result[:live].clone()
            previous[name] = result
    return values


def verify(batch, values, weights, layer=3):
    b = batch.batch_id

    def check(name, expected):
        compare(b, layer, name, expected, values.pop(f"{b}.{name}"))

    def sigmoid(x):
        return div(torch.ones_like(x), 1 + exp(-x))

    logits, q, scale, shared, ids = fixture(batch)
    check("ids", ids.int())
    if (ids.sort().values.diff() == 0).any():
        raise ValueError("duplicate expert in fixture")
    chosen = sigmoid(logits).gather(1, ids)
    total = torch.zeros(batch.n, 1)
    for j in range(8):
        total += chosen[:, j:j+1]
    prob = 2.5 * (chosen / total)
    check("prob", prob)
    hits, table, src, groups = _group(ids.int(), 0)
    check("hits", hits)
    check("table", table)
    if (len(src), int(table[0, 0])) != ((136, 9), (0, 0), (8, 8))[b]:
        raise ValueError("unexpected hit count or tile geometry")
    merged = shared.float()
    if len(src):
        gq = q[src]
        check("expert_q", gq)
        # Independent CPU INT8 products use original checkpoint rows.
        # The only native vector operations replayed are Exp and Div.
        up = torch.empty(len(src), H, dtype=BF)
        for sl, prefix in groups:
            matrix, scales = projection(weights, prefix, ("gate", "up"), layer)
            acc = torch._int_mm(gq[sl], matrix.T)
            up[sl] = (acc.float() * scales.T * scale[src[sl]]).to(BF)
        g, u = up.float().chunk(2, 1)
        g = g.clamp_max(10.)
        a, t = dynamic((g * sigmoid(g) * u.clamp(-10., 10.)).to(BF))
        check("expert_activation", a)
        check("expert_down_scale", t.expand(-1, 8))
        z = torch.empty(len(src), H, dtype=I32)
        expert = torch.empty_like(up)
        for sl, prefix in groups:
            matrix, scales = projection(weights, prefix, ("down",), layer)
            z[sl] = torch._int_mm(a[sl], matrix.T)
            expert[sl] = (z[sl].float() * scales.T * t[sl]).to(BF)
        check("expert_down", z)
        for j in range(8):
            live, = torch.where(hits[:, j] >= 0)
            merged[live] += expert[hits[live, j]].float() * prob[live, j:j+1]
        if torch.equal(shared, merged.to(BF)):
            raise ValueError("no observable routed contribution")
    check("merged", merged.to(BF))
    print("exact group replay", b, "rows", batch.n, "hits", len(src),
          "experts", len(groups), "tiles", int(table[0, 0]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--layer", type=int, choices=(3,24), default=3)
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--path", type=Path, default=Path("/runs/group-test.safetensors"))
    args = parser.parse_args()
    if os.environ.get("GLM_PHYSICAL", "").split() != ["8"]:
        raise RuntimeError("single development card required")
    digest = sha256(args.library.read_bytes()).hexdigest()
    weights = local_weights(args.layer)
    if args.verify:
        with safe_open(args.path, framework="pt") as archive:
            meta = archive.metadata()
            if meta["library_sha256"] != digest or int(meta.get("layer",3)) != args.layer:
                raise ValueError("capture version changed")
            values = {k: archive.get_tensor(k) for k in archive.keys()}
        import torch_npu
        torch.npu.set_device(0)
        print("native rank", mapping(ctypes.CDLL("libascendcl.so")))
        for batch in CASES:
            verify(batch, values, weights, args.layer)
        if values:
            raise ValueError(f"unchecked outputs {list(values)}")
    else:
        with devices(args.library) as (dev,):
            values = run(dev, weights, args.layer)
        save_file(values, args.path, metadata=dict(library_sha256=digest, layer=str(args.layer)))
        os.chown(args.path, int(os.environ["GLM_UID"]), int(os.environ["GLM_GID"]))


if __name__ == "__main__":
    main()
