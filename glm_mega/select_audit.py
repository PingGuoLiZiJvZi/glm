"""Audit Top-512 decisions using saved per-request prefixes or fresh prompts.

./cpu.sh taskset -c 12-19 env OMP_NUM_THREADS=8 python3 -m glm_mega.select_audit --scan D4/4 D2/2
OMP_NUM_THREADS=12 ./dev.sh python3 -m glm_mega.select_audit D4/4 D2/2
OMP_NUM_THREADS=12 ./dev.sh python3 -m glm_mega.select_audit P4096/0 P8192/0

Keep the original matrix shapes for projection hashes. Only changed layer
and owner pairs need rescoring. Larger batches can supply smaller batches
when the frozen query hashes match exactly.
For fresh prompts first run score_audit --sdot --cache. The ordered mHC
chain consumes saved attention and FFN outputs without rerunning those layers.
"""
import argparse
import ctypes
from hashlib import sha256
import json
from pathlib import Path

import torch
from safetensors import safe_open

from . import reference
from .check_dsa import _combined, _compress, _index_norm, _rms, _select
from .check_mhc import _replay as mhc, _whole64
from .device import mapping
from .int_mm import DotProduct
from .mhc_cube_ref import split_dot
from .oracle import version
from .ordered import div, exp, linear, sqrt
from .protocol import Batch, Boundary, Request
from .snapshot import Recorder, compare, describe
from .weights import EMBED, PREFIX, Weights


def emit(kind, **args):
    print(json.dumps(dict(kind=kind, **args), allow_nan=False), flush=True)


class Snapshot:
    """Verify only tensors used by this audit, avoiding full KV and trace reads."""
    def __init__(self, path):
        self.file = safe_open(path, framework="pt", device="cpu")
        record = self.file.metadata()["record"]
        self.digest = sha256(record.encode()).hexdigest()
        self.meta = json.loads(record)
        b = self.meta["batch"]
        self.batch = Batch(**dict(b, requests=tuple(Request(**r) for r in b["requests"])))
        self.desc = self.meta["tensors"]
        if self.meta["format"] != 1 or set(self.desc) != set(self.file.keys()):
            raise ValueError(f"invalid snapshot manifest {path}")

        for key,source in self.meta.get("replicas",{}).items():
            if key in self.desc or self.meta["events"][key] != self.desc[source] or source!="0."+key[2:]:
                raise ValueError(f"invalid replicated tensor {key}")
            self.desc[key]=self.desc[source]

    def __getitem__(self, key):
        x = self.file.get_tensor(self.meta.get("replicas",{}).get(key,key))
        if describe(x) != self.desc[key]:
            raise ValueError(f"corrupt tensor {key}")
        return x


def checked(meta, layer, name, x):
    key = f"0.{layer}.{name}"
    if describe(x) != meta["events"][key]:
        raise ValueError(f"ordered hash differs at {key}")
    return x


def prefix(directory, cpu, stop):
    """Only load PP0 state when score_audit has not saved the needed inputs."""
    state = {}
    need = {(r.request_id,r.generation):r.history for r in cpu.batch.requests}
    for step in reversed(range(cpu.batch.batch_id)):
        prev = Snapshot(directory/f"{step}.safetensors")
        if prev.batch.batch_id != step or prev.meta["config"] != cpu.meta["config"]:
            raise ValueError(f"prefix version mismatch at step {step}")
        for req in prev.batch.requests:
            owner = req.request_id, req.generation
            if owner not in need:
                continue
            if need.pop(owner) != req.end:
                raise ValueError(f"wrong prefix position for {owner}")
            for i in range(3, 24, 4):
                key = "state."+reference.state_key(req,i)+"pools"
                if prev.desc[key] != cpu.desc[key]:
                    raise ValueError(f"changed prefix pools {key}")
            for i in range(stop):
                base = reference.state_key(req, i)
                fields = ("kv", "pools", "tail") if i%4 == 3 else ("conv", "vk")
                for field in ("position", *fields):
                    state[base+field] = prev["state."+base+field]
        if not need:
            return state
    raise ValueError(f"missing previous owner states {need}")


def changes(cpu, ordered):
    batch = cpu.batch
    if (batch.mode != "decode" or batch.row_map != tuple(range(batch.n)) or
            any(r.history//4 != 1024 or r.end//4 != 1024 for r in batch.requests)):
        raise ValueError("expected request-ordered decode with 1024 unchanged pools")
    result = {}
    for i in range(3, 24, 4):
        selected = checked(ordered.meta, i, "selected", ordered[f"{i}.selected"])
        for j, req in enumerate(batch.requests):
            base = reference.state_key(req, i)
            pool = "state."+base+"pools"
            for rank in range(4):
                if ordered.desc[f"{rank}.{i}.pools.{j}"] != cpu.desc[pool]:
                    raise ValueError(f"pool hash differs at layer {i} rank {rank} slot {j}")
            a = cpu[f"trace.{i}.{base}selected"]
            b = selected[j:j+1]
            end = 2048+req.end%4
            for x in (a, b):
                if x.size(0) != 1 or (x[0, end:] != -1).any() or (x[0, :end] < 0).any():
                    raise ValueError("invalid padding or missing position")
            compare(batch.batch_id, i, f"tail {j}", a[0, 2048:end], b[0, 2048:end])
            if not torch.equal(a[0, :end], b[0, :end]):
                result.setdefault(i, {})[j] = (pool, a, b)
    return result


def cpu_queries(w, cpu, cache, state, layers):
    batch = cpu.batch
    events = cpu.meta["events"]
    pre = {}
    if cache is None:
        record = Recorder(batch.batch_id, previous=(events, {}))

        def observe(i, name, x):
            record(i, name, x)
            if i in layers and name == "attn.pre":
                pre[i] = x

        reference.run(w, batch, cpu["input"], state, reference.Trace(observe), stop=max(layers)+1)
    else:
        if (cache.batch != batch or cache.meta["canonical"] != cpu.digest
                or cache.meta["sdot"] <= 0 or cache.meta["hashes"] !=
                sum(int(k.split(".")[0]) < 24 for k in events)):
            raise ValueError("wrong canonical score cache")
        for i in layers:
            key = f"{i}.attn.pre"
            pre[i] = cache[key]
            if describe(pre[i]) != events[key]:
                raise ValueError(f"CPU score cache hash differs at {key}")

    result = {}
    trace = reference.Trace(Recorder(batch.batch_id, previous=(events, {})))
    for i, h in pre.items():
        layer = reference.Layer(i, w, trace)
        qa = layer.quantized("self_attn.q_a_proj", h)
        qc = reference.rms(qa, layer.w("self_attn.q_a_layernorm.weight"))
        iq = reference.project(qc, layer.w("self_attn.indexer.wq_b.weight"))
        iw = reference.project(h, layer.w("self_attn.indexer.weights_proj.weight"))
        result[i] = h, iq, iw
    return result


def ordered_query(w, meta, i, h):
    def weight(name):
        return w.get(f"{PREFIX}layers.{i}.self_attn."+name, 0, runtime=True)

    def pair(suffix):
        return torch.cat([weight(key+suffix) for key in ("q_a_proj", "kv_a_proj_with_mqa")])

    x, scale = reference.dynamic(h)
    acc = torch._int_mm(x, pair(".weight").T)
    checked(meta, i, "latent", acc)
    low = (acc.float()*pair(".weight_scale").reshape(1, -1)*scale).bfloat16()[:, :1536]
    qc = checked(meta, i, "qc", _rms(low, weight("q_a_layernorm.weight"), sqrt))
    iq = checked(meta, i, "iq", linear(qc, weight("indexer.wq_b.weight")))
    iw = checked(meta, i, "iw", linear(h, weight("indexer.weights_proj.weight")))
    return h, iq, iw


def ordered_queries(w, data, layers, saved):
    meta = data.meta
    result = {}
    for i in layers:
        if i in saved:
            values = tuple(t[:data.batch.n] for t in saved[i])
            if all(describe(t) == meta["events"][f"0.{i}.{field}"]
                   for t, field in zip(values, ("attn.pre", "iq", "iw"))):
                result[i] = values
    missing = layers.keys()-result.keys()
    if not missing:
        return result
    x = w[EMBED][data["input"].long()]
    checked(meta, 0, "embedding", x)
    x = x[:, None].expand(-1, 4, -1)
    for i in range(max(missing)+1):
        def weight(key):
            return w.get(f"{PREFIX}layers.{i}."+key, runtime=True)

        for kind, norm in (("attn", "input_layernorm"), ("ffn", "post_attention_layernorm")):
            h, post, comb = mhc(x, *(weight(kind+"_hc."+s) for s in ("fn", "scale", "base")),
                                weight(norm+".weight"), exp=exp, sqrt=sqrt, div=div,
                                projection=split_dot if len(x) >= 65 else None)
            for key, t in (("residual", x), ("pre", h), ("post", post), ("comb", comb)):
                checked(meta, i, kind+"."+key, t.flatten(1))
            if kind == "attn" and i in missing:
                result[i] = saved[i] = ordered_query(w, meta, i, h)
                if i == max(missing):
                    return result
            y = checked(meta, i, kind+".output", data[f"{i}.{kind}.output"])
            x = reference.post_mix(Boundary(y, x, post.unsqueeze(-1), comb))


def ranking(where, source, inputs, pools, history, expected):
    """Hold one owner's BF16 IQ, scaled IW and all keys fixed across orders."""
    _, iq, iw = inputs
    iq = iq.view(1, 32, 128)
    scaled = (iw.float()/64).bfloat16()
    cpu_q = (iq.float()*scaled.float().unsqueeze(-1)).sum(1)[0]
    ordered_q = _combined(iq, iw)
    products = pools.float()*ordered_q[0]
    scores = dict(cpu=pools.float() @ cpu_q,
                  ordered=_whole64(products[:, :64]+products[:, 64:]),
                  fp64=pools.double() @ (iq.double()*scaled.double().unsqueeze(-1)).sum(1)[0])
    selections = dict(cpu=reference.select(iq, scaled, pools, history),
                      ordered=_select(ordered_q, pools, history))
    compare(where["case"], where["layer"], source+".selected", expected, selections[source])
    ids = set((expected[0, :2048:4].long()//4).tolist())
    cuts, sets = {}, {}
    for method, score in scores.items():
        rank = score.argsort(descending=True, stable=True)
        chosen = rank[:512].sort().values
        if method in selections:
            compare(where["case"], where["layer"], source+"."+method,
                    selections[method][0, :2048:4].long()//4, chosen)
        pair = rank[511:513]
        a, b = score[pair].tolist()
        sets[method] = set(chosen.tolist())
        cuts[method] = dict(ids=pair.tolist(), scores=[a,b], gap=a-b,
                            lost=sorted(ids-sets[method]), gained=sorted(sets[method]-ids))
    emit("cut", **where, source=source, **cuts)
    return sets


def prompt_changes(cpu, ordered):
    from .masked import _mask
    batch = cpu.batch
    req = batch.requests[0]
    if (len(batch.requests) != 1 or req.history or req.decode or
            batch.row_map != tuple(range(batch.n)) or ordered.meta["prefix"]):
        raise ValueError("expected one request-ordered fresh prompt")
    updates = {}
    for i in range(3, 24, 4):
        key = reference.state_key(req, i)
        if cpu["state."+key+"position"].item() != req.end:
            raise ValueError(f"wrong committed position at layer {i}")
        field = f"{i}.{key}selected"
        a = cpu["trace."+field]
        b = ordered[f"{i}.selected"]
        if (a.shape != (batch.n, min(batch.n, 2051)) or b.shape != (batch.n, 2056)
                or a.dtype != torch.int32 or b.dtype != torch.int32
                or cpu.meta["events"][field] != cpu.desc["trace."+field]):
            raise ValueError(f"invalid prompt selection trace at layer {i}")
        for rank in range(4):
            if ordered.meta["events"][f"{rank}.{i}.selected"] != ordered.desc[f"{i}.selected"]:
                raise ValueError(f"rank {rank} selection differs at layer {i}")
            for name in ("pools", "tail"):
                path = f"{rank}.{i}.{name}.0"
                if ordered.desc[path] != ordered.desc[f"0.{i}.{name}.0"] or (
                        ordered.desc[path] != ordered.meta["events"][path]):
                    raise ValueError(f"rank {rank} {name} differs at layer {i}")
        a = torch.nn.functional.pad(a, (0, 2056-a.size(1)), value=-1)
        for start in range(0, batch.n, 512):
            left, right = a[start:start+512], b[start:start+512]
            _mask(start, left)
            if not torch.equal(left, right):
                _mask(start, right)
        rows = (a != b).any(1).nonzero().flatten()
        if len(rows):
            updates[i] = (rows, a[rows, :2048:4]//4, b[rows, :2048:4]//4)
    return updates


def prompt_pools(w, data, queries, ordered):
    """Reproduce each side's compressed keys from the same pre used for IQ/IW."""
    req = data.batch.requests[0]
    result = {}
    for i, (h, _, _) in queries.items():
        def weight(name):
            return w.get(f"{PREFIX}layers.{i}.self_attn.indexer."+name, runtime=ordered)
        project = linear if ordered else reference.project
        k = project(h, weight("wk.weight"))
        g = project(h, weight("index_kpool_compress_gate"))
        scale, bias = weight("k_norm.weight").float(), weight("k_norm.bias").float()
        tail = torch.empty(0, 2, 128)
        ape = weight("index_kpool_compress_ape")
        if ordered:
            checked(data.meta, i, "ik", k)
            checked(data.meta, i, "ig", g)
            pools, rest = _compress(_index_norm(k, scale, bias, sqrt), g, tail, ape, exp, div)
            stored = lambda name: data[f"0.{i}.{name}.0"]
        else:
            keys = torch.nn.functional.layer_norm(k.float(), (128,), scale, bias, 1e-6)
            pools, rest = reference.compress(keys, g.float(), tail, ape)
            stored = lambda name: data["state."+reference.state_key(req, i)+name]
        compare(data.batch.batch_id, i, "pools", stored("pools"), pools)
        compare(data.batch.batch_id, i, "tail", stored("tail"), rest)
        result[i] = pools
    return result


def cpu_combined(inputs):
    _, iq, iw = inputs
    # Preserve the CPU recorder's full prompt shape for the head reduction.
    return (iq.view(-1, 32, 128).float()*(iw/64).float().unsqueeze(-1)).sum(1)


def prompt_scores(inputs, pools, rows, combined):
    """Use one CPU GEMV per original prefix, including its exact matrix height."""
    _, iq, iw = inputs
    iq = iq[rows].view(-1, 32, 128)
    iw = iw[rows]
    scaled = (iw.float()/64).bfloat16().unsqueeze(-1)
    q = combined[rows]
    keys = pools[:(int(rows[-1])+1)//4].float()
    counts = (rows+1)//4
    cpu = torch.full((len(rows), len(keys)), -torch.inf)
    for t, count in enumerate(counts.tolist()):
        cpu[t, :count] = keys[:count] @ q[t]
    if len(keys) >= 32768:
        from .ordered_pool import audit_scores
        actual = audit_scores(_combined(iq, iw), keys, rows)
    else:
        products = keys[None]*_combined(iq, iw)[:, None]
        actual = _whole64(products[:, :, :64]+products[:, :, 64:])
    gold = (iq.double()*scaled.double()).sum(1) @ keys.double().T
    future = torch.arange(len(keys))[None, :] >= counts[:, None]
    for values in (cpu, actual, gold):
        if not (torch.isfinite(values) | future).all():
            raise ValueError("non-finite selection score")
        values.masked_fill_(future, -torch.inf)
    return dict(cpu=cpu, ordered=actual, fp64=gold)


def cut(scores):
    # Both reported boundary IDs must match stable descending order.
    # Internal ties are immaterial after the selected IDs are sorted by time.
    if scores.size(1) >= 32768:
        values, ids = scores.topk(514, dim=1, sorted=True)
        ids = ids[:, :513].clone()
        tied = (values[:, 510:513] == values[:, 511:514]).any(1)
        if tied.any():
            ids[tied] = scores[tied].argsort(dim=1, descending=True, stable=True)[:, :513]
    else:
        ids = scores.argsort(dim=1, descending=True, stable=True)[:, :513]
    pair = ids[:, 511:513]
    values = scores.gather(1, pair)
    gap = values[:, 0]-values[:, 1]
    if ((gap == 0) & (pair[:, 0] >= pair[:, 1])).any():
        raise ValueError("higher ID won an exact Top-512 tie")
    return ids[:, :512].sort(1).values, pair, values, gap


def prompt_rank(label, layer, changes, left, right, verbose):
    rows, a, b = changes
    minima, ties, counts = {}, {}, {}
    sides = [(name, queries, pools, cpu_combined(queries))
             for name, (queries, pools) in (("cpu", left), ("ordered", right))]
    for begin in range(0, len(rows), 64):
        block = rows[begin:begin+64]
        scores = {f"{side}.{order}":score for side, queries, pools, combined in sides
                  for order, score in prompt_scores(queries, pools, block, combined).items()}
        sets, critical = {}, {}
        show = torch.full((len(block),), verbose, dtype=torch.bool)
        if begin == 0:
            show[0] = True
        for key, values in scores.items():
            sets[key], pair, margins, gap = cut(values)
            critical[key] = pair, margins, gap
            minima[key] = min(minima.get(key, float("inf")), float(gap.min()))
            ties[key] = ties.get(key, 0)+int((gap == 0).sum())
            show |= gap == 0
        for side, expected in (("cpu", a), ("ordered", b)):
            target = sets[side+"."+side]
            bad = (target != expected[begin:begin+len(block)]).any(1)
            if bad.any():
                row = int(block[bad.nonzero()[0, 0]])
                raise ValueError(f"{label} {side} Top-512 mismatch layer {layer} query {row}")
            for order in ("cpu", "ordered", "fp64"):
                if order == side:
                    continue
                key = side+"."+order
                changed = (target != sets[key]).any(1)
                counts[key] = counts.get(key, 0)+int(changed.sum())
                show |= changed
        counts["fp64_cross"] = counts.get("fp64_cross", 0)+int(
            (sets["cpu.fp64"] != sets["ordered.fp64"]).any(1).sum())
        for j in show.nonzero().flatten().tolist():
            u, v = a[begin+j], b[begin+j]
            slot = int((u != v).nonzero()[0, 0])
            x, y = set(u.tolist()), set(v.tolist())
            emit("prompt_cut", case=label, layer=layer, row=int(block[j]),
                 first_slot=slot*4, cpu_position=int(u[slot])*4, ordered_position=int(v[slot])*4,
                 cpu_only=sorted(x-y), ordered_only=sorted(y-x),
                 cuts={k:dict(ids=p[j].tolist(), scores=s[j].tolist(), gap=float(g[j]))
                       for k, (p, s, g) in critical.items()})
    return dict(minimum_gaps=minima, tied_rows=ties, fp64_cross=counts.pop("fp64_cross"),
                changed_at_fixed_input=counts)


def audit_prompt(w, label, cpu, ordered, path, config, saved, verbose):
    from .score_audit import first_event
    layers = prompt_changes(cpu, ordered)
    req = cpu.batch.requests[0]
    first = next(((i, int(r[0])) for i, (r, _, _) in layers.items()), None)
    emit("prompt_selection", case=label, step=cpu.batch.batch_id,
         request_id=req.request_id, generation=req.generation,
         first_common_event=first_event(cpu.meta["events"], ordered.meta["events"]),
         first_selected=first, changed={i:len(data[0]) for i, data in layers.items()},
         tie_rule="lower pool ID first, emit chronologically")
    if not layers or w is None:
        return
    if not path.exists():
        raise ValueError(f"run score_audit --sdot --cache {label} before prompt selection audit")
    cache = Snapshot(path)
    with DotProduct():
        left = cpu_queries(w, cpu, cache, {}, layers)
        old = prompt_pools(w, cpu, left, False)
        torch.set_num_threads(ordered.meta["threads"])
        try:
            right = ordered_queries(w, ordered, layers, saved)
            new = prompt_pools(w, ordered, right, True)
        finally:
            torch.set_num_threads(config["threads"])
    for i, changed in layers.items():
        stats = prompt_rank(label, i, changed, (left[i], old[i]), (right[i], new[i]), verbose)
        differences = {}
        for name, x, y in zip(("attn.pre", "iq", "iw", "pools"),
                              (*left[i], old[i]), (*right[i], new[i])):
            diff = x.view(torch.int16) != y.view(torch.int16)
            first = int(diff.flatten().byte().argmax()) if diff.any() else None
            differences[name] = dict(count=int(diff.sum()),
                                     first=divmod(first, x.size(1)) if first is not None else None)
        downstream = {}
        for kind in ("attn", "ffn"):
            key = f"{i}.{kind}.output"
            x, y = cache[key], ordered[key]
            if (cache.desc[key] != cpu.meta["events"][key] or
                    any(ordered.desc[key] != ordered.meta["events"][f"{r}.{key}"] for r in range(4))):
                raise ValueError(f"{label} downstream event differs at {key}")
            rows = changed[0]
            downstream[key] = int((x[rows] != y[rows]).any(1).sum())
        emit("prompt_layer", case=label, layer=i, checked=len(changed[0]), **stats,
             inputs=differences, changed_in_saved_downstream=downstream)


def audit(w, directory, step, config, saved, verbose=False):
    label = f"{directory.name}/{step}"
    cpu = Snapshot(directory/f"{step}.safetensors")
    ordered = Snapshot(directory/f"ordered-{step}.safetensors")
    batch = cpu.batch
    if (batch != ordered.batch or batch.batch_id != step or cpu.meta["config"] != ordered.meta["source"]
            or (config is not None and config != cpu.meta["config"])):
        raise ValueError(f"batch or configuration mismatch at {label}")
    compare(label, 0, "input", cpu["input"], ordered["input"])
    path = directory/f"score-cpu-{step}.safetensors"
    if batch.mode == "prefill":
        return audit_prompt(w, label, cpu, ordered, path, config, saved, verbose)
    layers = changes(cpu, ordered)
    cache = Snapshot(path) if w is not None and layers and path.exists() else None
    stop = max(layers)+1 if layers and w is not None and cache is None else 0
    state = prefix(directory, cpu, stop)
    emit("selection", case=label, step=step, changed={i:list(v) for i,v in layers.items()},
         changed_count=sum(map(len,layers.values())), pool_hashes_exact=True)
    if not layers or w is None:
        return
    with DotProduct():
        left = cpu_queries(w, cpu, cache, state, layers)
        torch.set_num_threads(ordered.meta["threads"])
        try:
            right = ordered_queries(w, ordered, layers, saved)
        finally:
            torch.set_num_threads(config["threads"])
    for i, rows in layers.items():
        for j, (pool, a, b) in rows.items():
            req = batch.requests[j]
            where = dict(case=label, step=step, layer=i, row=j,
                         request_id=req.request_id, generation=req.generation)
            l, r = [tuple(t[j:j+1] for t in side[i]) for side in (left, right)]
            keys = cpu[pool]
            x = ranking(where, "cpu", l, keys, req.history, a)
            y = ranking(where, "ordered", r, keys, req.history, b)
            emit("cross", **where, pre_iq_iw_differences=[
                int((s!=t).sum()) for s,t in zip(l, r)],
                cpu_only=sorted(x["cpu"]-y["ordered"]), ordered_only=sorted(y["ordered"]-x["cpu"]),
                replacements_at_fixed_order={k:len(x[k]-y[k]) for k in x})


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="*", default=["D1/1", "D1/2"])
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--scan", action="store_true", help="CPU-only comparison of saved decisions")
    parser.add_argument("--rows", action="store_true", help="report all changed prompt cutoffs")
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
    saved = {}
    for item in args.records:
        case, step = item.rsplit("/", 1)
        audit(w, args.root/case, int(step), config, saved, args.rows)


if __name__ == "__main__":
    main()
