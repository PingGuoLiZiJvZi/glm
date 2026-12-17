"""Single-card probe of sparse and chunked masked attention on a fresh prompt."""
import argparse
import ctypes
from hashlib import sha256
import os
from pathlib import Path
from statistics import median

import torch
from safetensors.torch import load_file, save_file

from .device import mapping
from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare


N, CHUNK = 2176, 512
ENDS = (1, 2048, 2049, 2050, 2051, 2052, 2053, 2054, 2055, N)


def positions():
    """Keep complete four-token pools and the entire unpooled causal tail."""
    col = torch.arange(2056, dtype=torch.int32)
    selected = torch.where(col < torch.arange(1, N+1)[:, None], col, -1)
    for end in range(2052, N+1):
        count, tail = divmod(end, 4)
        # Skip opposite sides of a page boundary, the first pool and the
        # newest full pool, then spread holes across the prefix.
        if end <= 2055:
            omit = [31, 32, 0, count-1][end-2052]
        else:
            omit = (torch.arange(count-512)*16 + end-2056) % (count-1)
        keep = torch.ones(count, dtype=torch.bool)
        keep[omit] = False
        selected[end-1].fill_(-1)
        selected[end-1, :2048] = torch.arange(4*count).view(count, 4)[keep].flatten()
        selected[end-1, 2048:2048+tail] = 4*count + torch.arange(tail)
    return selected


def create(path):
    from .attention import attention
    from .masked import native
    from .ordered import exp

    rng = torch.Generator().manual_seed(1243)
    q = torch.randn(N, 16, 512, generator=rng).bfloat16()
    kv = torch.randn(N, 512, generator=rng).bfloat16()
    selected = positions()
    q[:, 0].zero_()
    # A very large masked score must not set the softmax maximum.
    for end, key in ((2052, 124), (2053, 128), (2054, 0), (2055, 2048)):
        q[end-1, 1] = kv[key] * 4.
    expected = native(q, kv, selected, exp, details=True)
    print("native masked attention ready", flush=True)
    old = attention(q, kv, selected, exp)
    save_file(dict(q=q, kv=kv, selected=selected, old=old, **expected), path)
    if "GLM_UID" in os.environ and "GLM_GID" in os.environ:
        os.chown(path, int(os.environ["GLM_UID"]), int(os.environ["GLM_GID"]))
    print("native references", N, path, flush=True)


class Buffer:
    def __init__(self, dev, shape, dtype=torch.float32):
        self.dev, self.shape, self.dtype = dev, torch.Size(shape), dtype
        self.guard = 512 // dtype.itemsize
        self.size = self.shape.numel() + 2*self.guard
        buf = torch.full((self.size,), -81., dtype=dtype)
        buf[self.guard:-self.guard] = torch.nan
        self.addr = dev.put(buf) + 512

    def read(self, name):
        buf = self.dev.get(self.addr-512, self.size, self.dtype)
        if not (buf[:self.guard].eq(-81.).all() and buf[-self.guard:].eq(-81.).all()):
            raise ValueError(f"{name} wrote outside allocation")
        return buf[self.guard:-self.guard].view(self.shape)


def launch(p):
    batch = Batch(0, (Request(0, 1, 0, N, False, True),))
    p.freeze([batch.graph])
    p.bind([batch])
    addr = p.dev.get(p.queue, 1, torch.int64).item()
    p.dev.put(torch.tensor([0, N, 0, 1, 0, 1, 0, 0], dtype=torch.int32), addr)
    r = execute([p])[0][0]
    ticks = list(r["ticks"].values())
    if len(ticks) != len(p.ops) or sum(ticks) != r["end"]-r["start"]:
        raise ValueError("incomplete masked trace")
    return ticks


def chain(p, label, args, workspace, vt, dst, raw=None):
    from .causal import emit

    q, kv, idx, pages, stride = args
    start = len(p.ops)
    emit(p, label, q, kv, pages, stride, workspace.addr, vt.addr, dst.addr,
         selected=idx, limit=N)
    ops = p.ops[start:]
    blocks = (N+CHUNK-1)//CHUNK
    if [op[0] for op in ops] != [31, 32, 33, 30] + [31, 33, 30]*(blocks-1):
        raise ValueError("unexpected masked operation sequence")
    if any(op[28] for op in ops):
        raise ValueError("isolation descriptors must bypass shape dispatch")
    for code in (31, 33, 30):
        field = 5 if code == 31 else 1
        group = [op for op in ops if op[0] == code]
        if [op[27] for op in group] != list(range(0, N, CHUNK)):
            raise ValueError(f"unexpected offsets for op {code}")
        for op in group:
            if op[field] != workspace.addr:
                raise ValueError("expected a single reused score buffer")
            if raw is not None:
                op[field] += op[27]*16*N*4
    p.labels[start:] = [f"{label}.{i}.{op[0]}" for i, op in enumerate(ops)]
    if raw is not None:
        # Capture pre-softmax scores with separate QK calls after the chain.
        # They have no concurrent transpose, so each must join immediately.
        for op in ops:
            if op[0] == 31:
                copy = op.copy()
                copy[5] = raw.addr + op[27]*16*N*4
                copy[29] = 0
                p.ops.append(copy)
                p.labels.append(f"raw.{op[27]}")
    return start, len(p.ops)


def compare_scores(name, ref, actual):
    # Each consecutive pair of 8-query groups covers the same K prefix.
    for first in range(0, N, 16):
        k = first+16
        rows = slice(first*16, k*16)
        if not actual[rows, k:].isnan().all():
            raise ValueError(f"{name} wrote columns past {k} at row {first}")
        compare(0, 3, f"{name}.rows{first}-{k-1}", ref[rows, :k], actual[rows, :k])


def trial(d, data):
    compare(0, 3, "selected", positions(), data["selected"])
    q, idx = d.put(data["q"]), d.put(data["selected"])
    count, stride = N//128, 24
    physical = 1 + (torch.arange(count)*7+5) % count
    kv = torch.full((count+2, 128, 512), torch.nan, dtype=torch.bfloat16)
    kv[physical] = data["kv"].view(count, 128, 512)
    table = torch.zeros(2, stride, dtype=torch.int32)
    table[1, :count] = physical
    args = q, d.put(kv), idx, d.put(table), stride
    vt = Buffer(d, (512, N))
    scores = Buffer(d, (CHUNK*16, N))
    out = lambda: Buffer(d, (N, 16, 512), torch.bfloat16)
    p = Program(d)
    runs = []
    for i in range(5):
        old, new = out(), out()
        p.add(f"old.{i}", 21, *args, old.addr)
        start, stop = chain(p, i, args, scores, vt, new)
        runs.append((start, stop, old, new))
    ticks = launch(p)
    old_us = [ticks[s-1]/50 for s, _, _, _ in runs]
    new_us = [sum(ticks[s:t])/50 for s, t, _, _ in runs]
    s, t, *_ = runs[-1]
    parts = {c: sum(ticks[i] for i in range(s, t) if p.ops[i][0] == c)/50
             for c in (31, 32, 33, 30)}
    print("P", N, "old_us", old_us, "masked_us", new_us,
          "median_after_first_us", median(old_us[1:]), median(new_us[1:]),
          "last_by_op_us", parts, flush=True)

    # Keep score diagnostics separate from the timed, unmodified workspace.
    debug = Program(d)
    raw, prob = Buffer(d, (N*16, N)), Buffer(d, (N*16, N))
    debug_vt, dst = Buffer(d, (512, N)), out()
    chain(debug, "debug", args, prob, debug_vt, dst, raw)
    launch(debug)
    compare_scores("raw", data["raw"], raw.read("raw"))
    compare_scores("prob", data["prob"], prob.read("prob"))
    compare(0, 3, "debug.vt", data["vt"], debug_vt.read("debug.vt"))
    compare(0, 3, "debug.out", data["out"], dst.read("debug.out"))
    compare(0, 3, "vt", data["vt"], vt.read("vt"))
    # Reused columns beyond the final block's live K can hold old values.
    final = scores.read("scores")
    start = (N-1)//CHUNK*CHUNK
    for first in range(start, N, 16):
        offset, k = first-start, first+16
        compare(0, 3, f"reused.final.prob.{first}", data["prob"][first*16:k*16, :k],
                final[offset*16:(offset+16)*16, :k])
    for i, (_, _, old, new) in enumerate(runs):
        compare(0, 3, f"old.{i}", data["old"], old.read("old"))
        compare(0, 3, f"new.{i}", data["out"], new.read("new"))
    print("exact against respective references, raw/prob/VT/BF16 PV and guards",
          "ends/live", [(e, int((data["selected"][e-1]>=0).sum())) for e in ENDS], flush=True)
    delta = data["old"].view(torch.int16) != data["out"].view(torch.int16)
    if delta.any():
        i, h, c = (int(v) for v in torch.unravel_index(delta.byte().argmax(), delta.shape))
        pos = data["selected"][i]
        keys = data["kv"][pos[pos >= 0].long()].double()
        gold = ((keys @ data["q"][i, h].double())/16).softmax(0) @ keys[:, c]
        print("old vs masked BF16 differences", int(delta.sum()), "first", (i, h, c),
              "old, masked, FP64", float(data["old"][i, h, c]),
              float(data["out"][i, h, c]), float(gold), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--file", type=Path, default=Path("/runs/masked-2176.safetensors"))
    args = parser.parse_args()
    if args.native:
        import torch_npu
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so")) != [8]:
            raise ValueError("single development device required")
        create(args.file)
    else:
        print("library", args.library, sha256(args.library.read_bytes()).hexdigest(), flush=True)
        with devices(args.library) as (dev,):
            trial(dev, load_file(args.file))


if __name__ == "__main__":
    main()
