"""Single-card op 20 isolation. Capture and --verify run in separate processes.

Tests use synthetic prefixes and no model weights. The independent CPU replay
uses native Exp, Sqrt and Div for the hardware's FP32 instruction boundaries.
"""
import argparse
import ctypes
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

from .check_dsa import _combined, _compress, _index_norm, _select
from .device import mapping
from .isolate import capture
from .ordered import div, exp, sqrt
from .protocol import Batch, Request, CONTEXT
from .runtime import Program, devices, execute
from .snapshot import compare

BF = torch.bfloat16
STRIDE = 2056


def cases():
    # Multi-page write, different tail lengths, 2051 -> 2052, two cutoff
    # ties, and an unsplit scan with more than 4096 visible pools.
    mixed = ((0, 1), (1, 2), (2, 2), (3, 6), (126, 5), (2047, 7),
             (2051, 1), (4096, 1), (20483, 1), (131, 166))
    yield Batch(0, [Request(i, 1, h, p, bool(h and p == 1), True)
                    for i, (h, p) in enumerate(mixed)])
    yield Batch(1, [Request(i, 1, h, 1, True, False)
                    for i, h in enumerate((2047, 2048, 2050, 131072))])
    # Exactly fill the last page. The empty tail cannot address a new page.
    yield Batch(2, [Request(0, 1, CONTEXT - 1, 1, True, False)])


def addresses(table, slot, positions, width):
    return table[slot, positions // width].long() * width + positions % width


def fixture(batch):
    rng = torch.Generator().manual_seed(5320+batch.batch_id)

    def random(*shape):
        return torch.randn(*shape, generator=rng)

    n = batch.n
    k, gate = random(n, 128).to(BF), random(n, 128).to(BF)
    iq, iw = random(n, 32, 128).to(BF), random(n, 32).to(BF)
    kv = random(n, 512).to(BF)
    vectors = (k, gate, iq, iw, kv, random(128), random(128), random(4, 128))
    lengths = [(r.end+127)//128 for r in batch.requests]
    # Guard pages at both ends. Logical adjacencies need not be physical.
    pages = torch.randperm(sum(lengths), generator=rng, dtype=torch.int32)+1
    table = torch.zeros(len(lengths), max(lengths), dtype=torch.int32)
    for slot, ids in enumerate(pages.split(lengths)):
        table[slot, :len(ids)] = ids
    pools = random(len(pages)+2, 32, 128).to(BF)
    tail = random(len(lengths)+1, 3, 2, 128)
    if batch.batch_id == 0:
        k[0].zero_()
        first = sum(r.length for r in batch.requests[:6])
        iw[first].zero_()  # all 513 pools tie, including the newly formed one
        iq[first+1].zero_()
        iq[first+1, 0, 0] = 1
        iw[first+1, 0] = 64
        where = addresses(table, 7, torch.arange(1024), 32)
        pools.view(-1, 128)[where] = 0
        # High IDs strictly outrank the ties at the cutoff.
        pools.view(-1, 128)[where[[17, 900, 1017]], 0] = 1
    return vectors, table, pools, tail


def _check_main(dev, ptr, pages, batch, table, kv):
    updated = torch.cat([addresses(table, i, torch.arange(r.history, r.end), 128)
                         for i, r in enumerate(batch.requests)])
    # Compare all cache bytes in 32 MiB windows, including both guard pages.
    for start in range(0, pages*128, 32768):
        n = min(32768, pages*128-start)
        expected = torch.full((n, 512), -8., dtype=BF)
        mask = (updated >= start) & (updated < start+n)
        expected[updated[mask]-start] = kv[mask]
        compare(batch.batch_id, 3, f"main[{start}:]", expected, dev.get(ptr+start*1024, expected.shape))


def run(dev, batch, values):
    vectors, table, pools, tail = fixture(batch)
    main = dev.put(torch.full((len(pools), 128, 512), -8., dtype=BF))
    ptr, tail_ptr = dev.put(pools), dev.put(tail)
    guard = torch.full((batch.graph+2, STRIDE), -777, dtype=torch.int32)
    output = dev.put(guard)
    p = Program(dev)
    p.add("indexer", 20, *map(dev.put, vectors), main, ptr, tail_ptr,
          dev.put(table), table.size(1), output+4*STRIDE, dev.alloc(40*1024*4))
    p.freeze([batch.graph])
    p.bind([batch])
    print("isolated op 20", execute([p]), flush=True)
    _check_main(dev, main, len(pools), batch, table, vectors[4])
    changed = torch.cat([addresses(table, i, torch.arange(r.history//4, r.end//4), 32)
                         for i, r in enumerate(batch.requests)])
    prefix = f"{batch.batch_id}."
    after = dev.get(ptr, pools.shape).view(-1, 128)
    values[prefix+"pools"] = after[changed]
    after[changed] = pools.view(-1, 128)[changed]
    compare(batch.batch_id, 3, "untouched pools", pools, after.view_as(pools))
    updated_tail = dev.get(tail_ptr, tail.shape, tail.dtype)
    compare(batch.batch_id, 3, "tail guard", tail[-1], updated_tail[-1])
    values[prefix+"tail"] = updated_tail[:-1].clone()
    ids = dev.get(output, guard.shape, guard.dtype)
    values[prefix+"selected"] = ids[1:1+batch.n].clone()
    ids[1:1+batch.n] = -777
    compare(batch.batch_id, 3, "padding and output guards", guard, ids)


def verify(batch, values):
    vectors, table, pools, tail = fixture(batch)
    k, gate, iq, iw, _, weight, bias, ape = vectors
    keys = _index_norm(k, weight, bias, sqrt)
    q = _combined(iq, iw)
    groups, selected = [], []
    rest = torch.zeros_like(tail[:-1])
    start = 0
    for i, req in enumerate(batch.requests):
        rows = slice(start, start+req.length)
        new, raw = _compress(keys[rows], gate[rows], tail[i, :req.history%4], ape, exp, div)
        rest[i, :len(raw)] = raw
        groups.append(new)
        old = addresses(table, i, torch.arange(req.history//4), 32)
        bank = torch.cat((pools.view(-1, 128)[old], new))
        selected.append(_select(q[rows], bank, req.history))
        start += req.length
    for key, expected in (("pools", torch.cat(groups)), ("tail", rest),
                          ("selected", torch.cat(selected))):
        compare(batch.batch_id, 3, key, expected, values.pop(f"{batch.batch_id}.{key}"))
    print("exact indexer replay", batch.batch_id, "rows", batch.n, "graph", batch.graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--path", type=Path, default=Path("/runs/index-test.safetensors"))
    args = parser.parse_args()
    if os.environ.get("GLM_PHYSICAL", "").split() != ["8"]:
        raise RuntimeError("single development card required")
    if args.verify:
        import torch_npu
        torch.npu.set_device(0)
        print("native rank", mapping(ctypes.CDLL("libascendcl.so")))
        values = load_file(args.path)
        for batch in cases():
            verify(batch, values)
        if values:
            raise ValueError(f"unchecked outputs {list(values)}")
    else:
        values = {}
        with devices() as (dev,):
            for batch in cases():
                run(dev, batch, values)
        capture(values, args.path)


if __name__ == "__main__":
    main()
