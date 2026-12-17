"""PP0 Top-512 audit for request-ordered mixed batches and continuations.

./cpu.sh python3 -m glm_mega.mixed_selection --scan M128/32 G1-M129/32
OMP_NUM_THREADS=12 ./dev.sh python3 -m glm_mega.mixed_selection M4096/32 G2/64 C8192/1

For full rescoring prepare score_audit --sdot --cache first. A carried ordered
state requires the preceding ordered snapshot, including its original FP32 tail.
"""
import argparse
import ctypes
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F

from . import reference
from .check_dsa import _compress, _index_norm
from .device import mapping
from .int_mm import DotProduct
from .masked import _mask
from .oracle import version
from .ordered import div, exp, linear, sqrt
from .score_audit import first_event
from .select_audit import (Snapshot, checked, cpu_combined, cpu_queries, cut, emit,
                           ordered_queries, prompt_scores)
from .snapshot import compare, describe, fingerprint
from .weights import PREFIX, Weights


LAYERS = range(3, 24, 4)


def _pair(directory, step, config):
    cpu = Snapshot(directory/f"{step}.safetensors")
    ordered = Snapshot(directory/f"ordered-{step}.safetensors")
    b = cpu.batch
    if (b.batch_id != step or b != ordered.batch or b.row_map != tuple(range(b.n))
            or cpu.meta["config"] != ordered.meta["source"]
            or (config is not None and cpu.meta["config"] != config)):
        raise ValueError(f"{directory}/{step} batch, row order or configuration differs")
    compare(step, 0, "input", cpu["input"], ordered["input"])
    return cpu, ordered


def _shared(data, field):
    for rank in range(4):
        if data.meta["events"][f"{rank}.{field}"] != data.desc[field]:
            raise ValueError(f"rank {rank} event differs at {field}")
    return data[field]


def _state(data, slot, layer):
    """Read canonical state by owner, ordered state by the slot of this step."""
    req = data.batch.requests[slot]
    if "source" in data.meta:
        values = []
        for name in ("pools", "tail"):
            field = f"{layer}.{name}.{slot}"
            key = "0."+field
            for rank in range(4):
                other = f"{rank}.{field}"
                if data.desc[other] != data.desc[key] or data.meta["events"][other] != data.desc[key]:
                    raise ValueError(f"rank {rank} state differs at {field}")
            values.append(data[key])
        pools, tail = values
    else:
        key = "state."+reference.state_key(req, layer)
        compare(data.batch.batch_id, layer, key+"position", torch.tensor([req.end], dtype=torch.int32),
                data[key+"position"])
        pools, tail = data[key+"pools"], data[key+"tail"]
    if (pools.shape != (req.end//4, 128) or pools.dtype != torch.bfloat16
            or tail.shape != (req.end%4, 2, 128) or tail.dtype != torch.float32):
        raise ValueError(f"wrong pools or tail at layer {layer} slot {slot}")
    return pools, tail


def histories(directory, cpu, ordered):
    """Recover the exact pool and partial-pool inputs used by each recorder."""
    batch, config = cpu.batch, cpu.meta["config"]
    need = {(r.request_id, r.generation): (slot, r.history)
            for slot, r in enumerate(batch.requests) if r.history}
    prefix = ordered.meta["prefix"]
    state, records = {}, {}
    if "preset" in prefix:
        from .preset import restore
        saved,_,actual=restore(directory,batch.batch_id,batch,config,only_pools=True)
        if actual!=prefix:raise ValueError("changed preset")
        for slot,r in enumerate(batch.requests):
            for i in LAYERS:
                k=reference.state_key(r,i)
                init=saved[k+"pools"],saved[k+"tail"]
                state[slot,i]=init,init
        return state
    # An empty prefix with nonzero history denotes state carried by freeze()
    # or --resume-ordered. Never substitute the canonical predecessor here.
    if need and not prefix:
        step = batch.batch_id-1
        # G3 has two live publications. Step 2 advances the survivors of
        # step 0 before the other flight (step 1) has been acknowledged.
        if directory.name == "G3" and batch.batch_id == 2:
            step = 0
        file = f"ordered-{step}.safetensors"
        if step < 0 or ordered.meta.get("resumed_from", file) != file:
            raise ValueError("incorrect ordered predecessor")
        left, right = _pair(directory, step, config)
        for j, old in enumerate(left.batch.requests):
            owner = old.request_id, old.generation
            if owner not in need:
                continue
            slot, end = need.pop(owner)
            if end != old.end:
                raise ValueError(f"ordered predecessor position differs for {owner}")
            for i in LAYERS:
                state[slot, i] = _state(left, j, i), _state(right, j, i)
    elif prefix:
        if "resumed_from" in ordered.meta:
            raise ValueError("conflicting prefix sources")
        if directory.name in ("G2", "C8192") and any(r.history and not r.decode for r in batch.requests):
            raise ValueError("continuation requires the ordered predecessor")
        for step in reversed(range(batch.batch_id)):
            if not need:
                break
            prev = Snapshot(directory/f"{step}.safetensors")
            if prev.batch.batch_id != step or prev.meta["config"] != config:
                raise ValueError(f"prefix version mismatch at step {step}")
            ids = prev["input"][torch.tensor(prev.batch.row_map).argsort()]
            start = 0
            for j, old in enumerate(prev.batch.requests):
                owner = old.request_id, old.generation
                segment = ids[start:start+old.length]
                start += old.length
                if owner not in need:
                    continue
                slot, end = need.pop(owner)
                if end != old.end:
                    raise ValueError(f"prefix position differs for {owner}")
                records.setdefault(str(step), []).append([*owner, old.history, old.length, fingerprint(segment)])
                if end == batch.requests[slot].history:
                    for i in LAYERS:
                        initial = _state(prev, j, i)
                        state[slot, i] = initial, initial
                if old.history:
                    need[owner] = slot, old.history
    if need or records != prefix:
        raise ValueError(f"missing or mismatched selection prefix {need}")
    return state


def changes(cpu, ordered, state):
    """Check every causal selection. Keep only the owner-local rows that differ."""
    batch = cpu.batch
    layers = {}
    for i in LAYERS:
        selected = _shared(ordered, f"{i}.selected")
        if selected.dtype != torch.int32 or selected.shape != (batch.n, 2056):
            raise ValueError(f"wrong ordered selection layout at layer {i}")
        start = 0
        for slot, req in enumerate(batch.requests):
            field = f"{i}."+reference.state_key(req, i)+"selected"
            a = cpu["trace."+field]
            if (a.shape != (req.length, min(2051, req.end)) or a.dtype != torch.int32
                    or cpu.meta["events"][field] != cpu.desc["trace."+field]):
                raise ValueError(f"invalid selection trace at {field}")
            a = F.pad(a, (0, 2056-a.size(1)), value=-1)
            b = selected[start:start+req.length]
            for side, data in enumerate((cpu, ordered)):
                pools, tail = _state(data, slot, i)
                if req.history:
                    old, prior = state[slot, i][side]
                    compare(batch.batch_id, i, f"old pools slot {slot}", old, pools[:len(old)])
                    if len(old) == len(pools):
                        compare(batch.batch_id, i, f"old tail slot {slot}", prior, tail[:len(prior)])
            for first in range(0, req.length, 512):
                x, y = a[first:first+512], b[first:first+512]
                _mask(req.history+first, x)
                if not torch.equal(x, y):
                    _mask(req.history+first, y)
            rows = (a != b).any(1).nonzero().flatten()
            if len(rows):
                layers.setdefault(i, {})[slot] = (start, rows, a[rows, :2048:4]//4,
                                                  b[rows, :2048:4]//4)
            start += req.length
    return layers


def rebuild(w, data, queries, state, layers, *, ordered):
    """Project on the original batch, compress each changed owner's rows alone."""
    out = {}
    for i, slots in layers.items():
        def weight(name):
            return w.get(f"{PREFIX}layers.{i}.self_attn.indexer."+name, runtime=ordered)
        x = queries[i][0]
        project = linear if ordered else reference.project
        k = project(x, weight("wk.weight"))
        g = project(x, weight("index_kpool_compress_gate"))
        scale, bias = weight("k_norm.weight").float(), weight("k_norm.bias").float()
        ape = weight("index_kpool_compress_ape")
        if ordered:
            checked(data.meta, i, "ik", k)
            checked(data.meta, i, "ig", g)
            k = _index_norm(k, scale, bias, sqrt)
        else:
            k = F.layer_norm(k.float(), (128,), scale, bias, 1e-6)
        for slot, (start, *_) in slots.items():
            req = data.batch.requests[slot]
            rows = slice(start, start+req.length)
            if req.history:
                old, tail = state[slot, i][int(ordered)]
            else:
                old, tail = g[:0], k.new_empty(0, 2, 128)
            if ordered:
                new, rest = _compress(k[rows], g[rows], tail, ape, exp, div)
            else:
                new, rest = reference.compress(k[rows], g[rows].float(), tail, ape)
            pools = torch.cat((old, new))
            expected, end = _state(data, slot, i)
            compare(data.batch.batch_id, i, f"pools slot {slot}", expected, pools)
            compare(data.batch.batch_id, i, f"tail slot {slot}", end, rest)
            out[i, slot] = tuple(t[rows] for t in queries[i]), pools
    return out


class _ByPosition:
    """Map absolute query positions to rows in this request's current chunk."""
    def __init__(self, x, history):
        self.x, self.history = x, history

    def __getitem__(self, positions):
        return self.x[positions-self.history]


def _scores(inputs, pools, history):
    # prompt_scores needs absolute positions for causal counts, but IQ, IW
    # and the head reduction must keep exactly the current owner's shape.
    combined = _ByPosition(cpu_combined(inputs), history)
    vectors = (None, _ByPosition(inputs[1], history), _ByPosition(inputs[2], history))
    return lambda rows: prompt_scores(vectors, pools, rows+history, combined)


def rank(where, req, change, left, right, verbose):
    start, rows, a, b = change
    scoring = {name: _scores(*side, req.history)
               for name, side in (("cpu", left), ("ordered", right))}
    counts, ties, minima = {}, {}, {}
    cross = 0
    for first in range(0, len(rows), 64):
        block = rows[first:first+64]
        show = torch.full((len(block),), verbose, dtype=torch.bool)
        if not first:
            show[0] = True
        cuts, ids = {}, {}
        for name, expected in (("cpu", a), ("ordered", b)):
            for order, values in scoring[name](block).items():
                key = name+"."+order
                chosen, pair, scores, gap = cut(values)
                ids[key], cuts[key] = chosen, (pair, scores, gap)
                minima[key] = min(minima.get(key, float("inf")), float(gap.min()))
                ties[key] = ties.get(key, 0)+int((gap == 0).sum())
                mismatch = (chosen != expected[first:first+len(block)]).any(1)
                if order == name and mismatch.any():
                    row = start+int(block[mismatch.nonzero()[0, 0]])
                    raise ValueError(f"{where} {name} Top-512 mismatch at batch row {row}")
                counts[key] = counts.get(key, 0)+int(mismatch.sum())
                show |= (gap == 0) | mismatch
        cross += int((ids["cpu.fp64"] != ids["ordered.fp64"]).any(1).sum())
        for j in show.nonzero().flatten().tolist():
            row = int(block[j])
            u, v = a[first+j], b[first+j]
            pos = int((u != v).nonzero()[0, 0])
            x, y = set(u.tolist()), set(v.tolist())
            emit("mixed_cut", **where, row=start+row, position=req.history+row,
                 first_slot=4*pos, cpu_position=4*int(u[pos]), ordered_position=4*int(v[pos]),
                 cpu_only=sorted(x-y), ordered_only=sorted(y-x),
                 cuts={k:dict(ids=p[j].tolist(), scores=s[j].tolist(), gap=float(g[j]))
                       for k, (p, s, g) in cuts.items()})
    return dict(checked=len(rows), fp64_cross=cross, tied_rows=ties,
                minimum_gaps=minima, changed_at_fixed_input=counts)


def audit(directory, step, w=None, config=None, *, verbose=False):
    label = f"{directory.name}/{step}"
    cpu, ordered = _pair(directory, step, config)
    state = histories(directory, cpu, ordered)
    layers = changes(cpu, ordered, state)
    batch = cpu.batch
    first = next(((i, start+int(rows[0])) for i, slots in layers.items()
                  for start, rows, _, _ in slots.values()), None)
    emit("mixed_selection", case=label, step=step, mode=batch.mode, scan_only=w is None,
         prefix_source=("canonical" if ordered.meta["prefix"] else "ordered" if state else "fresh"),
         first_common_event=first_event(cpu.meta["events"], ordered.meta["events"]),
         first_selected=first, tie_rule="lower pool ID first, emit chronologically",
         changed={i:{j:len(d[1]) for j,d in slots.items()} for i,slots in layers.items()})
    if not layers or w is None:
        return
    path = directory/f"score-cpu-{step}.safetensors"
    if not path.exists():
        raise ValueError(f"run score_audit --sdot --cache {label} first")
    cache = Snapshot(path)
    with DotProduct():
        a = cpu_queries(w, cpu, cache, {}, layers)
        left = rebuild(w, cpu, a, state, layers, ordered=False)
        torch.set_num_threads(ordered.meta["threads"])
        try:
            b = ordered_queries(w, ordered, layers, {})
            right = rebuild(w, ordered, b, state, layers, ordered=True)
        finally:
            torch.set_num_threads(cpu.meta["config"]["threads"])
    for i, slots in layers.items():
        downstream = {}
        for field in ("attn.output", "ffn.output"):
            key = f"{i}.{field}"
            x, y = cache[key], _shared(ordered, key)
            if cache.desc[key] != cpu.meta["events"][key] or x.shape != y.shape:
                raise ValueError(f"{label} invalid downstream record {key}")
            downstream[field] = (x.view(torch.int16) != y.view(torch.int16)).any(1)
        for j, change in slots.items():
            req = batch.requests[j]
            where = dict(case=label, layer=i, slot=j, request_id=req.request_id, generation=req.generation)
            l, r = left[i, j], right[i, j]
            stats = rank(where, req, change, l, r, verbose)
            differences = {}
            for field, x, y in zip(("attn.pre", "iq", "iw", "pools"), (*l[0], l[1]), (*r[0], r[1])):
                diff = x.view(torch.int16) != y.view(torch.int16)
                ix = int(diff.flatten().byte().argmax()) if diff.any() else None
                differences[field] = dict(count=int(diff.sum()),
                                          first=divmod(ix,x.size(1)) if ix is not None else None)
            rows = change[0]+change[1]
            emit("mixed_owner", **where, **stats, inputs=differences,
                 changed_in_saved_downstream={k:int(x[rows].sum()) for k,x in downstream.items()})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", help="case/step relative to --root")
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--scan", action="store_true", help="CPU-only trace and prefix checks")
    parser.add_argument("--rows", action="store_true", help="print every changed cutoff")
    args = parser.parse_args()
    w = config = None
    if not args.scan:
        import torch_npu
        torch.npu.set_device(0)
        if mapping(ctypes.CDLL("libascendcl.so")) not in ([8],[9]):
            raise ValueError("single development card required")
        torch.manual_seed(5300)
        w = Weights()
        config = version(w, args.root/"inputs.json")
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    for record in args.records:
        name, step = record.rsplit("/", 1)
        audit(args.root/name, int(step), w, config, verbose=args.rows)


if __name__ == "__main__":
    main()
