"""Resume frozen L1 or L4 CPU reference steps without replaying earlier blocks.

OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.long_prefix L1 --sdot --blocks 1
OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.long_prefix L4 --sdot --owner 3
OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.long_prefix L4 --sdot

Owner workers keep the original global batch numbers. Run without --owner
to finish any missing prefixes and the single decode batch. Each checkpoint
is a normal oracle.step snapshot, including the boundary and all 45 layers.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from resource import getrusage, RUSAGE_SELF
from time import monotonic

import torch
from safetensors import safe_open

from . import oracle
from .budget import cases
from .inputs import load, schedule
from .int_mm import DotProduct
from .protocol import Batch, Feedback, Request
from .reference import EOS, state_key
from .shared_prefix import _layout, _link, _publish
from .snapshot import compare, describe, read
from .weights import Weights


SHAPES = {name: shape for name, shape, _ in cases() if name in ("L1", "L4")}


def _history(path):
    """Check the token log of an obsolete block without reading its growing KV."""
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["record"])
        record = meta["batch"]
        batch = Batch(**dict(record, requests=tuple(Request(**r) for r in record["requests"])))
        if meta["format"] != 1 or set(meta["tensors"]) != set(f.keys()):
            raise ValueError(f"{path} invalid snapshot manifest")
        data = {}
        for key in f.keys():
            if key in ("input", "control", "samples") or key.endswith(".position"):
                x = f.get_tensor(key)
                if describe(x) != meta["tensors"][key]:
                    raise ValueError(f"{path} corrupt {key}")
                data[key] = x
    return batch, data, meta


def _fields(layer, end):
    if layer%4 != 3:
        return _layout(layer)
    return {"kv": ((end, 512), torch.bfloat16), "pools": ((end//4, 128), torch.bfloat16),
            "tail": ((end%4, 2, 128), torch.float32)}


def checkpoint(path, expected, ids, config, *, full):
    """Only a full snapshot.read may supply state to a continuation."""
    batch, data, meta = read(path) if full else _history(path)
    if batch != expected or meta["config"] != config:
        raise ValueError(f"{path} batch or configuration mismatch")
    compare(batch.batch_id, "prefix", "input", ids, data["input"])
    fb = Feedback.unpack(batch, bytes(data["control"]), bytes(data["samples"]))
    tokens = data["logits"].argmax(1).tolist() if batch.y else []
    done = [r.request_id for r, token in zip(batch.requests, tokens) if token in EOS]
    if (fb != Feedback.from_samples(batch, tokens, done) or
            meta["feedback"] != dict(batch_id=batch.batch_id, commits=[asdict(c) for c in fb.commits])):
        raise ValueError(f"{path} feedback mismatch")
    state = oracle.subdict(data, "state.")
    keys = set()
    for req in batch.requests:
        for layer in range(45):
            base = state_key(req, layer)
            pos = state[base+"position"]
            if pos.shape != (1,) or pos.dtype != torch.int32 or pos.item() != req.end:
                raise ValueError(f"{path} wrong position for {base}")
            keys.add(base+"position")
            if full:
                for field, (shape, dtype) in _fields(layer, req.end).items():
                    value = state[base+field]
                    if value.shape != shape or value.dtype != dtype:
                        raise ValueError(f"{path} wrong state layout for {base}{field}")
                    keys.add(base+field)
    if state.keys() != keys:
        raise ValueError(f"{path} unexpected state owner or field")
    return state if full else None


def _jobs(directory, chunks, owner):
    """Reject a hole within an owner, but allow independent L4 workers."""
    missing = set()
    for i, (requests, tokens) in enumerate(chunks):
        if owner is not None and (requests[0].decode or requests[0].request_id != owner):
            continue
        path = directory/f"{i}.safetensors"
        owners = {(r.request_id, r.generation) for r in requests}
        exists = path.exists()
        if exists and missing.intersection(owners):
            raise ValueError(f"{path} missing an earlier prefix")
        if not exists:
            missing.update(owners)
        yield path, i, requests, tokens, exists


def _report(event, **fields):
    print(json.dumps(dict(event=event, **fields)), flush=True)


def generate(root, name, *, blocks=None, owner=None, backend=None):
    torch.manual_seed(5300)
    inputs = root/"inputs.json"
    prompts, frozen = load(inputs)
    rows = frozen[name]
    if rows != schedule(name, SHAPES[name], prompts):
        raise ValueError(f"{name} frozen request or token digest mismatch")
    if owner is not None and owner not in {r["request_id"] for r in rows}:
        raise ValueError("unknown prefix owner")
    if blocks is not None and blocks < 1:
        raise ValueError("expected a positive number of new steps")
    directory = root/name
    directory.mkdir(exist_ok=True)
    jobs = list(_jobs(directory, oracle.prefill_chunks(prompts, rows), owner))
    weights = Weights()
    config = oracle.version(weights, inputs)
    if backend is not None:
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    latest, state = {}, {}
    active = None
    generated = 0
    for index, (path, i, requests, tokens, exists) in enumerate(jobs):
        batch = Batch(i, requests)
        ids = torch.tensor(tokens, dtype=torch.int32)
        key = requests[0].request_id, requests[0].generation
        final = batch.mode == "decode"
        if exists:
            # Active states and a completed decode must pass every tensor digest.
            # During a resume, read other blocks' headers, IDs and positions only.
            checkpoint(path, batch, ids, config, full=final)
        elif name == "L1" and i == 0 and (root/"C8192/0.safetensors").exists():
            source = root/"C8192/0.safetensors"
            state = checkpoint(source, batch, ids, config, full=True)
            _link(source, path)
            active = key
            _report("linked", path=str(path), source=str(source), rows=batch.n)
        else:
            if generated == blocks:
                _report("paused", case=name, owner=owner, next_batch=i, generated=generated)
                return
            if not final and key != active:
                state.clear()
                active = None
            for req in requests:
                identity = req.request_id, req.generation
                if req.history and identity != active:
                    before = latest[identity]
                    state.update(checkpoint(*before, config, full=True))
            _report("start", case=name, batch=i, remaining=len(jobs)-index,
                    rows=batch.n, owners=[[r.request_id, r.generation, r.history, r.end] for r in requests])
            start = monotonic()
            _publish(path, weights, batch, ids, state, config, backend)
            elapsed = monotonic()-start
            generated += 1
            active = key
            _report("saved", case=name, batch=i, rows=batch.n, seconds=elapsed,
                    rows_per_second=batch.n/elapsed, bytes=path.stat().st_size,
                    peak_rss_mib=getrusage(RUSAGE_SELF).ru_maxrss/1024)
        if not final:
            latest[key] = (path, batch, ids)
    _report("complete", case=name, owner=owner, generated=generated, last_batch=jobs[-1][1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=SHAPES)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--owner", type=int, help="prefill just this request ID, no decode")
    parser.add_argument("--blocks", type=int, help="maximum NEW oracle steps, including decode")
    parser.add_argument("--sdot", action="store_true")
    args = parser.parse_args()
    with (DotProduct() if args.sdot else nullcontext()) as backend:
        generate(args.root, args.case, blocks=args.blocks, owner=args.owner, backend=backend)


if __name__ == "__main__":
    main()
