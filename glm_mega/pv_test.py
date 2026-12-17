"""Isolate FP32 PV (op 30), first with --native and then with --library."""
import argparse
import ctypes
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file, save_file

from .device import mapping
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare, finite


def cases():
    for k in (64, 128, 256):
        yield f"K{k}", 40, k, False  # 5 row groups x 4 panels, one per AIC
    for n in (256, 512):
        yield f"P{n}", n, n, True


def depth(group, stride, causal):
    return (group//2+1)*16 if causal else stride


def fixture(n, k, causal):
    gen = torch.Generator().manual_seed(512+n+k)
    logits = torch.randn(n*16, k, generator=gen)
    if causal:
        row = torch.arange(n*16)[:, None]//16
        logits.masked_fill_(torch.arange(k) > row, -torch.inf)
    p = logits.softmax(1)
    vt = torch.randn(512, k, generator=gen).bfloat16().float()
    # The second query can attend both first keys. HF32 loses these low
    # probability bits even if it uses a wider accumulator for the result.
    p[16].zero_()
    p[16, 0], p[16, 1] = .5 + 2.**-17, .5 - 2.**-17
    vt[0, 0], vt[0, 1] = 1., 0.
    vt[1, 0], vt[1, 1] = 1., -1.
    return p, vt


def check_probe(label, y):
    finite(label, y)
    if y.dtype != torch.float32:
        raise ValueError(f"{label} must output FP32")
    expected = torch.tensor([.5+2.**-17, 2.**-16])
    print(label, "precision probe", y[16, :2].tolist(), flush=True)
    compare(0, 3, label+" HF32 discriminator", expected, y[16, :2])


def native(path):
    import torch_npu
    torch.npu.set_device(0)
    if mapping(ctypes.CDLL("libascendcl.so")) != [8]:
        raise ValueError("single development card required")
    if hasattr(torch.npu, "matmul"):
        torch.npu.matmul.allow_hf32 = False
    saved = {}
    for label, n, k, causal in cases():
        p, vt = fixture(n, k, causal)
        y = torch.empty(n*16, 512)
        for g, rows in enumerate(p.split(128)):
            length = depth(g, k, causal)
            a = rows[:, :length].contiguous().npu()
            for j, panel in enumerate(vt.split(128)):
                b = panel[:, :length].contiguous().npu()
                y[g*128:(g+1)*128, j*128:(j+1)*128] = torch.mm(a, b.T).cpu()
        check_probe(label+" native", y)
        gold = p.double() @ vt.double().T
        print(label, "max abs vs FP64", float((gold-y.double()).abs().max()), flush=True)
        saved.update({label+".p":p, label+".vt":vt, label+".y":y})
    save_file(saved, path)
    print("Saved FP32 fixtures", path)


def trial(d, label, n, k, causal, data):
    p, vt, expected = (data[label+"."+s] for s in ("p", "vt", "y"))
    x, w = d.put(p), d.put(vt)
    batch = Batch(0, (Request(0, 1, 0, n, False, True),))
    prog = Program(d)
    guard = torch.full((batch.graph*16+2, 512), -81., dtype=torch.float32)
    dst = [d.put(guard) for _ in range(5)]
    for j, ptr in enumerate(dst):
        prog.add(f"pv.{j}", 30, x, w, ptr+guard[0].nbytes, k, int(causal))
    prog.freeze([batch.graph])
    prog.bind([batch])
    report = execute([prog])[0][0]
    us = [ticks/50 for ticks in report["ticks"].values()]
    warm = median(us[1:])
    nk = 8*sum(depth(g, k, causal) for g in range(n//8))
    print(label, "us", us, "warm median us", warm,
          "TFLOP/s", round(2*16*512*nk/warm/1.e6, 3),
          "logical GB/s", round((512*nk+32768*n)/warm/1.e3, 2), flush=True)
    for j, ptr in enumerate(dst):
        buf = d.get(ptr, guard.shape, guard.dtype)
        y = buf[1:n*16+1]
        compare(0, 3, f"{label}.{j} front guard", guard[0], buf[0])
        compare(0, 3, f"{label}.{j} padding and guard", guard[n*16+1:], buf[n*16+1:])
        if not j:
            check_probe(label+" op30", y)
            bits = y.view(torch.int32) != expected.view(torch.int32)
            if bits.any():
                print(label, "different elements", int(bits.sum()),
                      "max abs vs native", float((y-expected).abs().max()), flush=True)
        compare(0, 3, f"{label}.{j} FP32 PV", expected, y)
    print(label, "all five exact including guards", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="create independent torch_npu FP32 results")
    parser.add_argument("--file", type=Path, default=Path("/runs/pv-ref.safetensors"))
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    args = parser.parse_args()
    if args.native:
        native(args.file)
    else:
        data = load_file(args.file)
        with devices(args.library) as (dev,):
            for case in cases():
                trial(dev, *case, data)


if __name__ == "__main__":
    main()
