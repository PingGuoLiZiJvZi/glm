"""Single-card op 21 isolation with identical input in two page layouts.

Run once to capture, then in a separate process with --verify to replay.
The prefix, query and selection fixtures are synthetic, without model weights.
"""
import argparse
import ctypes
from hashlib import sha256
import os
from pathlib import Path

import torch
from safetensors import safe_open

from .check_dsa import _attention, _select
from .device import mapping
from .isolate import capture
from .ordered import exp
from .protocol import Batch, CONTEXT, Request
from .runtime import Program, devices, execute
from .snapshot import compare


BF = torch.bfloat16
PAGE, HEADS, DIM = 128, 16, 512


def cases():
    # A single batch crosses 31/32/33, 63/64/65 and the 128-position page.
    # The final decode also forces the 512-pool cutoff with a nonempty tail.
    mixed = ((30, 3), (62, 5), (126, 5), (4096, 1))
    yield Batch(0, tuple(Request(i, 1, h, n, n == 1, n != 1)
                         for i, (h, n) in enumerate(mixed)))
    yield Batch(1, tuple(Request(i, 1, h, 1, True, False)
                         for i, h in enumerate((2047, 2048, 2050, 131072))))
    yield Batch(2, (Request(0, 1, CONTEXT-1, 1, True, False),))
    yield Batch(3, tuple(Request(i,1,4096,1,True,False) for i in range(2)))
    yield Batch(4, (Request(0,1,4095,2,False,True),))


def fixture(batch):
    rng = torch.Generator().manual_seed(5321 + batch.batch_id)
    q = torch.randn(batch.n, HEADS, DIM, generator=rng).to(BF)
    q[:, 0].zero_()  # uniform attention, including odd final blocks
    sizes, selections = [], []
    for req in batch.requests:
        sizes.append((req.end + PAGE-1) // PAGE)
        pools = torch.zeros(req.end//4, 128, dtype=BF)
        pools[:, 0] = torch.randn(len(pools), generator=rng)
        pools[-1, 0] = 32.  # ensure the last full pool participates at 1M
        query = torch.zeros(req.length, 128)
        query[:, 0] = 1.
        selections.append(_select(query, pools, req.history))
    selected = torch.cat(selections)
    if batch.requests[-1].end == CONTEXT and selected[0, 2047] != CONTEXT-1:
        raise ValueError("last logical position must be selected")
    # Independent page and row tags exercise both address components. Keep
    # the full logical history on the card, even for the final 1M position.
    base = torch.randn(sum(sizes), 1, DIM, generator=rng).to(BF)
    rows = torch.randn(1, PAGE, DIM, generator=rng).to(BF)
    perm = torch.randperm(sum(sizes), generator=rng)
    if torch.equal(perm, torch.arange(len(perm))):
        raise ValueError("physical page permutation is the identity")
    return q, selected, sizes, base, rows, perm


def run(dev, batch, values):
    q, selected, sizes, base, rows, perm = fixture(batch)
    guard = torch.full((batch.graph+2, HEADS, DIM), -108., dtype=BF)
    kv = dev.alloc(len(perm)*PAGE*DIM*2)
    qptr, iptr = dev.put(q), dev.put(selected)
    target = dev.alloc(guard.nbytes)
    table = torch.full((len(sizes), max(sizes)), -1, dtype=torch.int32)
    page_table = dev.alloc(table.nbytes)
    p = Program(dev)
    p.add("sparse", 21, qptr, kv, iptr, page_table, table.size(1), target+guard[0].nbytes)
    p.freeze([batch.graph])
    p.bind([batch])
    control = None
    for name, order in (("contiguous", torch.arange(len(perm))), ("shuffled", perm)):
        for slot, ids in enumerate(order.argsort().split(sizes)):
            table[slot, :len(ids)] = ids
        dev.put(base[order] + rows, kv)
        dev.put(table, page_table)
        dev.put(guard, target)
        print("isolated op 21", batch.batch_id, name, execute([p]), flush=True)
        result = dev.get(target, guard.shape)
        live = result[1:1+batch.n].clone()
        result[1:1+batch.n] = guard[0]
        compare(batch.batch_id, 3, name + " padding and guards", guard, result)
        if control is None:
            control = live
        else:
            compare(batch.batch_id, 3, "same input with shuffled pages", control, live)
    values[f"{batch.batch_id}.attention"] = control
    values[f"{batch.batch_id}.selected"] = selected


def verify(batch, values):
    q, selected, sizes, base, rows, _ = fixture(batch)
    compare(batch.batch_id, 3, "selected", selected, values.pop(f"{batch.batch_id}.selected"))
    outputs, start = [], 0
    for req, pages in zip(batch.requests, base.split(sizes)):
        logical = (pages + rows).view(-1, DIM)[:req.end]
        span = slice(start, start + req.length)
        outputs.append(_attention(q[span], logical, selected[span], exp))
        start += req.length
    compare(batch.batch_id, 3, "attention", torch.cat(outputs),
            values.pop(f"{batch.batch_id}.attention"))
    print("exact sparse replay", batch.batch_id, "graph", batch.graph,
          "live positions", (selected >= 0).sum(1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--path", type=Path, default=Path("/runs/attention-test.safetensors"))
    args = parser.parse_args()
    if os.environ.get("GLM_PHYSICAL", "").split() != ["8"]:
        raise RuntimeError("single development card required")
    if args.verify:
        with safe_open(args.path, framework="pt") as archive:
            if archive.metadata()["library_sha256"] != sha256(Path("build/libglm_mega.so").read_bytes()).hexdigest():
                raise ValueError("capture version changed")
            values = {k: archive.get_tensor(k) for k in archive.keys()}
        import torch_npu
        torch.npu.set_device(0)
        print("native rank", mapping(ctypes.CDLL("libascendcl.so")))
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
