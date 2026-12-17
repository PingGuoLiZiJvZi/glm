"""Check full causal attention on reverse-mapped pages, starting at slot 1."""
import argparse
import ctypes
import os
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .causal import emit, native
from .device import mapping
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare, finite


def create(n, path):
    from .ordered import exp
    gen = torch.Generator().manual_seed(2056+n)
    q = torch.randn(n, 16, 512, generator=gen).bfloat16()
    q[:, 0].zero_()
    if n <= 512:
        with safe_open(f"/runs/P{n}/ordered-0.safetensors", framework="pt") as f:
            kv = f.get_tensor("0.3.kv.0")
            selected = f.get_tensor("3.selected")
    else:
        kv = torch.randn(n, 512, generator=gen).bfloat16()
        pos = torch.arange(2056, dtype=torch.int32)
        selected = torch.where(pos <= torch.arange(n)[:, None], pos, -1)
    expected = native(q, kv, selected, exp, details=True)
    save_file(dict(q=q, kv=kv, selected=selected, **expected), path)
    os.chown(path, int(os.environ["GLM_UID"]), int(os.environ["GLM_GID"]))
    print("native", n, path, flush=True)


def trial(d, n, data):
    q, kv, idx = (d.put(x) for x in (data["q"], data["kv"].view(-1, 128, 512).flip(0), data["selected"]))
    stride = n//128
    table = torch.zeros((2, stride), dtype=torch.int32)
    table[1] = torch.arange(stride-1, -1, -1)
    pages = d.put(table)
    p = Program(d)
    batch = Batch(0, (Request(0, 1, 0, n, False, True),))
    boxes = {}

    def output(key, name):
        ref = data[key]
        buf = torch.full((ref.numel()+32,), -81., dtype=ref.dtype)
        buf[16:-16] = torch.nan
        ptr = d.put(buf)
        boxes[name] = (key, ptr)
        return ptr+16*ref.element_size()

    raw = output("raw", "raw")
    logits = output("prob", "prob")
    vt = output("vt", "vt")
    p.add("raw", 31, q, kv, pages, stride, raw)
    for i in range(5):
        p.add(f"old{i}", 21, q, kv, idx, pages, stride, output("out", f"old{i}"))
        emit(p, i, q, kv, pages, stride, logits, vt, output("out", f"new{i}"))
    p.freeze([batch.graph])
    p.bind([batch])
    addr = d.get(p.queue, 1, torch.int64).item()
    d.put(torch.tensor([0, n, 0, 1, 0, 1, 0, 0], dtype=torch.int32), addr)
    ticks = execute([p])[0][0]["ticks"]
    old = [ticks[f"old{i}"]/50 for i in range(5)]
    parts = [[ticks[f"{i}.{label}"]/50 for label in ("qk","transpose","causal","pv")]
             for i in range(5)]
    new = [sum(row) for row in parts]
    print("P", n, "us old", old, "new", new, "last split", parts[-1],
          "warm medians", median(old[1:]), median(new[1:]), flush=True)
    prev = None
    for name, (key, ptr) in boxes.items():
        ref = data[key]
        buf = d.get(ptr, ref.numel()+32, ref.dtype)
        if not (buf[:16].eq(-81.).all() and buf[-16:].eq(-81.).all()):
            raise ValueError(f"P{n} {name} guard overwritten")
        actual = buf[16:-16].view_as(ref)
        if key in ("raw", "prob"):
            unused = torch.arange(n)[None, :]//16 > torch.arange(n*16)[:, None]//256
            if not actual[unused].isnan().all():
                raise ValueError(f"P{n} {key} wrote outside computed columns")
            actual[unused] = 0.
            ref = ref.masked_fill(unused, 0.)
        if name.startswith("old"):
            if prev is None:
                finite(name, actual)
                prev = actual
                delta = (actual != ref)
                if delta.any():
                    i,h,c = torch.unravel_index(delta.byte().argmax(), actual.shape)
                    keys = data["kv"][:i+1].double()
                    gold = ((keys @ data["q"][i,h].double())/16).softmax(0) @ keys[:,c]
                    print("old vs native", int(delta.sum()), "first", (int(i), int(h), int(c)),
                          "old, new, FP64", float(actual[i,h,c]), float(ref[i,h,c]), float(gold), flush=True)
            ref = prev
        compare(0, 3, f"P{n}.{name}", ref, actual)
    print("P", n, "native raw, probabilities, transpose, BF16 PV and guards exact", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--sizes", type=int, nargs="+", default=[128,256,512,1024,2048])
    args = parser.parse_args()
    files = [Path(f"/runs/causal-{n}.safetensors") for n in args.sizes]
    if args.native:
        import torch_npu
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so")) != [8]:
            raise ValueError("single development device required")
        for n, file in zip(args.sizes, files):
            create(n, file)
    else:
        with devices() as (d,):
            for n, file in zip(args.sizes, files):
                trial(d, n, load_file(file))


if __name__ == "__main__":
    main()
