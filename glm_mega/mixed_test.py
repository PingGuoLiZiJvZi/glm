"""Single-card mixed attention check. Generate native references separately."""
import argparse
import ctypes
import os
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file, save_file

from . import causal, decoded
from .device import mapping
from .protocol import Batch, Request
from .resident import specialize
from .runtime import Program, devices, execute
from .snapshot import compare


def batch(n, fallback=False):
    requests = [Request(i, 1, 4096, 1, True, False) for i in range(32)]
    if fallback:
        # Same graph, positions, Q and KV. A continued prompt in row 31
        # makes two prompt owners and must select op21 for all rows.
        requests[-1] = replace(requests[-1], decode=False, last=True, offset=4096)
    requests.append(Request(32, 1, 0, n-32, False, False))
    return Batch(int(fallback), tuple(requests))


def prompt_fixture(n):
    from .attention import attention
    from .ordered import exp
    g = torch.Generator().manual_seed(32000+n)
    p = n-32
    q = torch.randn(p, 16, 512, generator=g).bfloat16()
    q[:, 0].zero_()
    kv = torch.randn(p, 512, generator=g).bfloat16()
    pos = torch.arange(2056, dtype=torch.int32)
    selected = torch.where(pos <= torch.arange(p)[:, None], pos, -1)
    result = causal.native(q, kv, selected, exp, details=True)
    result.update(old=attention(q, kv, selected, exp), q=q, kv=kv, selected=selected)
    return result


def trial(d, n, dec, prompt):
    length = n-32
    # The decode fixture uses slots 32 down to 1 and shuffled physical pages.
    # Place the prompt in slot 0 in reverse page order. Poison unused rows.
    table = dec["pages"].clone()
    pages = n//128
    tail = torch.full((n, 512), torch.nan, dtype=torch.bfloat16)
    tail[:length] = prompt["kv"]
    table[0, :pages] = len(dec["kv"])+torch.arange(pages-1, -1, -1)
    kv = d.put(torch.cat((dec["kv"], tail.view(pages, 128, 512).flip(0))))
    pg, stride = d.put(table), table.size(1)
    q, idx = (d.put(torch.cat((dec[k], prompt[k]))) for k in ("q", "selected"))
    old, new = (torch.cat((dec[k], prompt[k])) for k in ("old", "out"))
    p = Program(d)
    boxes = {}

    def allocate(label, ref):
        data = torch.full((ref.numel()+32,), -71., dtype=ref.dtype)
        data[16:-16] = torch.nan
        ptr = d.put(data)
        boxes[label] = ptr, ref
        return ptr+16*ref.element_size()

    # Isolate intermediate tensors before testing the overlapping workspaces.
    p.add("prompt.raw", 31, q, kv, pg, stride, allocate("prompt.raw", prompt["raw"]))
    p.add("decode.raw", 34, q, kv, idx, pg, stride, allocate("decode.raw", dec["raw"]))
    diag = allocate("diag", new)
    causal.emit(p, "prompt", q, kv, pg, stride, allocate("prompt.prob", prompt["prob"]),
                allocate("prompt.vt", prompt["vt"]), diag)
    decoded.emit(p, "decode", q, kv, idx, pg, stride, allocate("decode.prob", dec["prob"]),
                 allocate("decode.vt", dec["vt"]), diag)
    for op in p.ops:
        op[28] = 1

    big = allocate("big", max((prompt["prob"], dec["vt"]), key=torch.numel))
    small = allocate("small", max((prompt["vt"], dec["prob"]), key=torch.numel))
    repeats = range(4)
    for i in repeats:
        p.add(f"old{i}", 21, q, kv, idx, pg, stride, allocate(f"old{i}", old))
        start = len(p.ops)
        out = allocate(f"new{i}", new)
        p.add(f"{i}.sparse", 21, q, kv, idx, pg, stride, out)
        causal.emit(p, i, q, kv, pg, stride, big, small, out)
        decoded.emit(p, i, q, kv, idx, pg, stride, small, big, out)
        for op in p.ops[start:]:
            op[28] = 1
    p.ops, p.labels = specialize(p, n)
    p.freeze([n])

    def check(fallback):
        for label, (ptr, ref) in boxes.items():
            buf = d.get(ptr, ref.numel()+32, ref.dtype)
            if not (buf[:16].eq(-71).all() and buf[-16:].eq(-71).all()):
                raise ValueError(f"M{n} {label} guard overwritten")
            got = buf[16:-16].view_as(ref)
            if fallback and not label.startswith(("old", "new")):
                if not got.isnan().all():
                    raise ValueError(f"M{n} {label} fast path was not skipped")
                continue
            if label in ("big", "small"):
                continue  # Each segment's exact contents checked separately.
            if label in ("prompt.raw", "prompt.prob"):
                unused = torch.arange(length)[None, :]//16 > torch.arange(length*16)[:, None]//256
                if not got[unused].isnan().all():
                    raise ValueError(f"M{n} {label} wrote past aligned prefix")
                got[unused] = 0.
                ref = ref.masked_fill(unused, 0.)
            compare(0, 3, f"M{n}.{label}", old if fallback else ref, got)

    def run(batches):
        p.bind(batches)
        for addr in d.get(p.queue, (len(batches), 16), torch.int64)[:, 0].tolist():
            rows = d.get(addr, (33, 8), torch.int32)
            rows[:, 3] = torch.arange(32, -1, -1)
            d.put(rows, addr)
        trace = execute([p])[0][-1]["ticks"]
        fallback = not causal.mixed_eligible(batches[-1])
        check(fallback)
        baseline = [trace[f"old{i}"]/50 for i in repeats]
        candidate = [sum(t for k, t in trace.items() if k.startswith(f"{i}."))/50 for i in repeats]
        print(f"M{n}", "fallback" if fallback else "split", "exact incl. guards",
              "us old", baseline, "candidate", candidate,
              "warm medians", median(baseline[1:]), median(candidate[1:]), flush=True)

    if n == 128:
        run([batch(n, True)])  # Split scratch must remain untouched.
        run([batch(n), batch(n, True), batch(n)])  # Same table, one launch.
    else:
        run([batch(n)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--sizes", type=int, nargs="+", choices=causal.SIZES,
                        default=[128, 256, 2048])
    args = parser.parse_args()
    prefix = Path("/runs/mixed-decoded.safetensors")
    paths = {n: Path(f"/runs/mixed-{n}.safetensors") for n in args.sizes}
    if args.native:
        import torch_npu
        from .decoded_test import fixture
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so")) != [8]:
            raise RuntimeError("single development device required")

        def save(data, path):
            save_file(data, path)
            os.chown(path, int(os.environ["GLM_UID"]), int(os.environ["GLM_GID"]))
            print("native", path, flush=True)
        save(fixture("mixed", [4097]*32), prefix)
        for n, path in paths.items():
            save(prompt_fixture(n), path)
    else:
        dec = load_file(prefix)
        with devices(args.library) as (d,):
            for n, path in paths.items():
                trial(d, n, dec, load_file(path))


if __name__ == "__main__":
    main()
