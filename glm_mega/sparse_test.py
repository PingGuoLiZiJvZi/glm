"""Single-card op 21 timing. Real layer 3 KV and indices, seeded BF16 queries."""
import argparse
import json
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .protocol import Batch, Request
from .runtime import Program, devices, execute
from .snapshot import compare, describe


def fixture(case, step):
    with safe_open(f"/runs/{case}/ordered-{step}.safetensors", framework="pt") as f:
        meta = json.loads(f.metadata()["record"])
        record = meta["batch"]
        record["requests"] = tuple(Request(**r) for r in record["requests"])
        batch = Batch(**record)
        kv = f.get_tensor("0.3.kv.0")
        selected = f.get_tensor("3.selected")
    req, = batch.requests
    if (req.history, req.length) != {"D1": (4096, 1), "P128": (0, 128)}[case]:
        raise ValueError("unexpected request")
    for name, t in (("0.3.kv.0", kv), ("0.3.selected", selected)):
        if describe(t) != meta["events"][name]:
            raise ValueError(f"{case} {name} differs from ordered replay")
    # Ordered snapshots retain the query hash only. Fix Q and page order for
    # both builds, including a uniform attention head and partial last pages.
    rng = torch.Generator().manual_seed(2056 + step)
    q = torch.randn(batch.n, 16, 512, generator=rng).to(torch.bfloat16)
    q[:, 0].zero_()
    pages = torch.randperm((req.end+127)//128, generator=rng, dtype=torch.int32)
    slots = kv.new_full((len(pages), 128, 512), -10.)
    slots.flatten(0, 1)[:req.end] = kv
    return batch, dict(q=q, kv=slots[pages.argsort()], selected=selected, pages=pages)


def trial(d, case, batch, inputs):
    p = Program(d)
    src = [d.put(inputs[k]) for k in ("q", "kv", "selected", "pages")]
    guard = torch.full((batch.graph+2, 16, 512), -81., dtype=torch.bfloat16)
    outputs = [d.put(guard) for _ in range(5)]
    for idx, ptr in enumerate(outputs):
        p.add(f"sparse.{idx}", 21, *src, len(inputs["pages"]), ptr+guard[0].nbytes)
    p.freeze([batch.graph])
    p.bind([batch])
    report = execute([p])[0][0]
    us = [ticks/50 for ticks in report["ticks"].values()]
    result = None
    for idx, ptr in enumerate(outputs):
        buf = d.get(ptr, guard.shape)
        value = buf[1:batch.n+1].clone()
        buf[1:batch.n+1] = guard[0]
        compare(batch.batch_id, 3, f"{case} guard {idx}", guard, buf)
        if result is None:
            result = value
        else:
            compare(batch.batch_id, 3, f"{case} repeat {idx}", result, value)
    print(case, "op21 us", us, "warm median us", median(us[1:]), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    libraries = parser.add_mutually_exclusive_group()
    libraries.add_argument("--before", type=Path)
    libraries.add_argument("--after", type=Path, default=Path("build/libglm_mega.so"))
    parser.add_argument("--file", type=Path, default=Path("/runs/bench-sparse.safetensors"))
    args = parser.parse_args()
    data = {} if args.before else load_file(args.file)
    with devices(args.before or args.after) as (d,):
        for case, step in (("D1", 1), ("P128", 0)):
            batch, inputs = fixture(case, step)
            output = trial(d, case, batch, inputs)
            for name, t in dict(inputs, output=output).items():
                key = f"{case}.{name}"
                if args.before:
                    data[key] = t
                else:
                    compare(step, 3, key, data[key], t)
    if args.before:
        save_file(data, args.file)
    print("Guards and repetitions exact.", "Baseline saved." if args.before else "Both cases exact.")


if __name__ == "__main__":
    main()
