"""Audit PP0 Top-8 decisions against the frozen CPU and ordered traces.

OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.score_audit natural-0/0 natural-0/1 P128/0
OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.score_audit --sdot --cache D2/2 D4/4

Use --rows for every changed row. Scores reconstructed on the CPU from
ordered logits are diagnostic only. The original NPU Exp/Div outputs for
all 288 experts are not in the snapshot.

--cache stores only checked canonical intermediates. It never skips new
ordered checks or FP64 rankings and does not cache the outcome of an audit.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch
from safetensors import safe_open

from .check_moe import _group
from .int_mm import DotProduct
from .oracle import version
from .reference import Trace, run, state_key
from .snapshot import Recorder, compare, describe, read, write
from .weights import PREFIX, Weights


def emit(kind, **values):
    print(json.dumps(dict(kind=kind, **values), allow_nan=False), flush=True)


def capture(i, field):
    return (field in ("ffn.pre", "gate.scores", "gate.ids", "attn.output", "ffn.output")
            or (i%4 == 3 and field == "attn.pre"))


def replay_cpu(weights, batch, data, info, state):
    expected = {k:v for k,v in info["events"].items() if int(k.split(".")[0]) < 24}
    saved = {k[6:]:v for k,v in data.items() if k.startswith("trace.")}
    check = Recorder(batch.batch_id, previous=(expected, saved))
    values = {}

    def record(i, field, value):
        check(i, field, value)
        if capture(i, field):
            values[f"{i}.{field}"] = value.clone()

    with DotProduct() as backend:
        out, updates = run(weights, batch, data["input"], state, Trace(record), stop=24)
    if not backend.calls or check.events != expected:
        raise ValueError("incomplete canonical PP0 replay")
    for key, tensor in updates.items():
        compare(batch.batch_id, key.split(".")[2], key, data["state."+key], tensor)
    for rank, part in enumerate(out.pack()):
        compare(batch.batch_id, 23, f"shard.{rank}", data[f"shard.{rank}"], part)
    state.update(updates)
    return values, len(expected), backend.calls


def restore_state(path, step, batch, config, state, prefixes):
    """Scan backwards once, reusing immutable hard-linked PP0 prefixes across cases."""
    missing = {}
    for r in batch.requests:
        if not r.history:
            continue
        key = state_key(r, 0)+"position"
        if key not in state or state[key].item() != r.history:
            missing[r.request_id,r.generation] = r
    for previous in reversed(range(step)):
        if not missing:
            break
        source = path/f"{previous}.safetensors"
        stat = source.stat()
        identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if identity not in prefixes:
            before, tensors, old = read(source)
            if old["config"] != config:
                raise ValueError(f"{source} prefix configuration differs")
            initial = {k[6:]:v for k,v in tensors.items()
                       if k.startswith("state.") and int(k.split(".")[3]) < 24}
            prefixes[identity] = before, initial
        before, initial = prefixes[identity]
        if before.batch_id != previous:
            raise ValueError(f"{source} prefix batch differs")
        for prior in before.requests:
            r = missing.pop((prior.request_id, prior.generation), None)
            if r is None:
                continue
            if prior.end != r.history:
                raise ValueError(f"{source} prefix history differs")
            prefix = f"{r.request_id}.{r.generation}."
            state.update({k:v for k,v in initial.items() if k.startswith(prefix)})
    if missing:
        raise ValueError(f"{path} missing prefix for {list(missing)}")


def cached_values(file, source, info):
    """Check tensor bytes directly against the canonical recorder's hashes."""
    expected = {}
    hashes = 0
    for key, desc in info["events"].items():
        layer, field = key.split(".",1)
        if int(layer) < 24:
            hashes += 1
            if capture(int(layer), field):
                expected[key] = desc
    values = {}
    with safe_open(file, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["record"])
        if (meta["canonical"] != source or meta["hashes"] != hashes or meta["sdot"] <= 0
                or meta["tensors"] != expected or set(f.keys()) != expected.keys()):
            raise ValueError(f"{file} differs from the checked canonical replay")
        for key, desc in expected.items():
            values[key] = f.get_tensor(key)
            if describe(values[key]) != desc:
                raise ValueError(f"{file} corrupt canonical {key}")
    return values, hashes, meta["sdot"]


def validate_ordered(data, events):
    """Verify the routing inputs and the consumer's grouping on all four ranks."""
    for i in range(24):
        fields = ["ffn.pre", "attn.output", "ffn.output"]
        if i >= 3:
            fields += ["router", "ids", "prob"]
        for field in fields:
            key = f"{i}.{field}"
            actual = describe(data[key])
            for rank in range(4):
                if events[f"{rank}.{key}"] != actual:
                    raise ValueError(f"ordered event mismatch {rank}.{key}")
        if i < 3:
            continue
        for rank in range(4):
            hits, table, rows, _ = _group(data[f"{i}.ids"], rank)
            key = f"{rank}.{i}."
            if events[key+"hits"] != describe(hits) or events[key+"table"] != describe(table):
                raise ValueError(f"ordered group differs {key}")
            if (events[key+"expert_down"][0] != [len(rows),4096]
                    or events[key+"merged"][0] != list(data[f"{i}.ffn.output"].shape)):
                raise ValueError(f"incomplete ordered downstream events {key}")


def top(scores):
    return scores.argsort(dim=1, descending=True, stable=True)[:, :9]


def differs(ids, order):
    return (ids != order[:, :8]).any(1)


def detail(ids, order, score, row):
    experts = order[row].tolist()
    scores = score[row, order[row]].tolist()
    return dict(ids=ids[row].tolist(), ranked=experts, scores=scores,
                margin=scores[7]-scores[8],
                tied_slots=[j for j in range(8) if scores[j] == scores[j+1]])


def audit_layer(label, layer, weights, cpu, ordered, verbose):
    key = f"{layer}."
    name = f"{PREFIX}layers.{layer}.mlp.gate."
    gate = weights[name+"weight"].double()
    bias = weights[name+"e_score_correction_bias"]
    x, y = (data[key+"ffn.pre"] for data in (cpu, ordered))
    a, b = cpu[key+"gate.ids"], ordered[key+"ids"].long()
    cpu_scores, logits = cpu[key+"gate.scores"], ordered[key+"router"]
    cpu_rescore = 1 / (1 + (-logits).exp()) + bias
    # Both exact inputs enter separate FP64 gate projections. Also re-score
    # the saved ordered logits to distinguish dot-product and sigmoid effects.
    left = (x.double() @ gate.T).sigmoid() + bias.double()
    right_logits = y.double() @ gate.T
    right = right_logits.sigmoid() + bias.double()
    scores = dict(cpu64=left, ordered64=right, cpu32=cpu_scores,
                  ordered_logits64=logits.double().sigmoid()+bias.double(),
                  cpu_on_ordered_logits32=cpu_rescore)
    ranks = {tag:top(score) for tag,score in scores.items()}
    compare(label, layer, "canonical Top-8", a, ranks["cpu32"][:, :8])
    mismatch = {k:differs(a if k == "cpu64" else b, r)
                for k,r in ranks.items() if k != "cpu32"}
    # The canonical router makes a *stable FP32* decision. An FP64 swap
    # entirely within a proven FP32 tie is an explained order change. Require
    # exact scores for both experts, including the FP64-to-FP32 rounding.
    unresolved = {k:v.clone() for k,v in mismatch.items()}
    for row in mismatch["cpu64"].nonzero().flatten().tolist():
        ranked = ranks["cpu64"][row,:8]
        changed_slots = ranked != a[row]
        ids = torch.stack((ranked[changed_slots], a[row,changed_slots]))
        rounded = left[row,ids].float()
        if (torch.equal(rounded[0], rounded[1]) and
                torch.equal(rounded,cpu_scores[row,ids]) and
                torch.equal(top(left[row:row+1].float())[0,:8],a[row])):
            unresolved["cpu64"][row]=False
            emit("explained_fp32_tie",case=label,layer=layer,row=row,
                 ids=ids.tolist(),fp64=left[row,ids].tolist(),fp32=rounded.tolist())
    bad = torch.stack(list(unresolved.values())).any(0)
    changed = (a != b).any(1)
    sets = (a.sort(1).values != b.sort(1).values).any(1)
    pre = x != y
    stable_diff = differs(ranks["cpu64"][:, :8], ranks["ordered64"])
    stats = dict(layer=layer, pre_rows=int(pre.any(1).sum()), changed=int(changed.sum()),
                 set_changed=int(sets.sum()), slots=int((a!=b).sum()),
                 fp64_cross=int(stable_diff.sum()), same_pre_changed=int((changed & ~pre.any(1)).sum()),
                 mismatches={k:int(v.sum()) for k,v in mismatch.items()},
                 max_logit_error=float((right_logits-logits.double()).abs().max()))
    margins, ties = {}, {}
    for tag, rank in ranks.items():
        adjacent = -scores[tag].gather(1, rank).diff(dim=1)
        equal = (adjacent == 0) & changed[:, None]
        ties[tag] = int(equal.any(1).sum())
        for row, slot in equal.nonzero().tolist():
            pair = rank[row,slot:slot+2].tolist()
            emit("tie", case=label, layer=layer, row=row, slot=slot, source=tag,
                 pair=pair, cpu=a[row].tolist(), ordered=b[row].tolist(),
                 pair_scores={k:s[row,pair].tolist() for k,s in scores.items()},
                 ordered_logits=logits[row,pair].tolist(), bias=bias[pair].tolist())
        if changed.any():
            gaps = adjacent[changed]
            margins[tag] = [float(gaps.min()), float(gaps[:,7].min())]
    stats.update(tied_rows=ties, minimum_adjacent_and_cut=margins)
    rows = changed | bad
    first = None
    for row in rows.nonzero().flatten().tolist():
        wrong = [tag for tag,mask in mismatch.items() if mask[row]]
        if first is not None and not (verbose or wrong):
            continue
        event = dict(case=label, layer=layer, row=row, pre_elements=int(pre[row].sum()),
                     mismatch=wrong, set_changed=bool(sets[row]))
        if changed[row]:
            j = int((a[row] != b[row]).nonzero()[0, 0])
            pair = [int(a[row,j]), int(b[row,j])]
            event.update(slot=j, pair=pair, pair_scores={k:s[row,pair].tolist() for k,s in scores.items()})
            if first is None:
                first = event
        if wrong or verbose:
            event["critical"] = {tag:detail(a if tag in ("cpu64","cpu32") else b, order,
                                             scores[tag], row) for tag,order in ranks.items()
                                 if wrong or tag in ("cpu64", "ordered64")}
            emit("row", **event)
    return stats, first, int(bad.sum())


def first_event(cpu_events, events):
    # Compare event payload hashes in execution order. The ordered recorder
    # flattens residual/post/comb after the row dimension.
    for name, (_, dtype, digest) in cpu_events.items():
        if int(name.split(".")[0]) >= 24:
            break
        other = events.get("0."+name)
        if other and other[1:] != [dtype, digest]:
            return name


@torch.inference_mode()
def audit(weights, path, step, config, state, verbose, prefixes, cache):
    label = f"{path.name}/{step}"
    original = path/f"{step}.safetensors"
    batch, data, info = read(original)
    other, ordered, meta = read(path/f"ordered-{step}.safetensors")
    if (batch != other or batch.batch_id != step or
            meta["source"] != info["config"] or info["config"] != config):
        raise ValueError(f"{label} reference configuration differs")
    compare(label, 0, "input", data["input"], ordered["input"])
    validate_ordered(ordered, meta["events"])
    saved = path/f"score-cpu-{step}.safetensors"
    hit = cache and saved.exists()
    if cache:
        # Bind the cache to every original tensor digest, input, batch,
        # configuration and event, independent of the ordered implementation.
        with safe_open(original, framework="pt", device="cpu") as f:
            source = sha256(f.metadata()["record"].encode()).hexdigest()
    if hit:
        cpu, hashes, calls = cached_values(saved, source, info)
    else:
        restore_state(path, step, batch, config, state, prefixes)
        cpu, hashes, calls = replay_cpu(weights, batch, data, info, state)
        if cache:
            write(saved, batch, cpu, canonical=source, hashes=hashes, sdot=calls)
    emit("replay", case=label, n=batch.n, cpu_threads=config["threads"], hashes=hashes,
         sdot=calls, cached=hit, prefixes_read=len(prefixes),
         ordered_threads=meta["threads"], ordered_code=meta["code"]["ordered.py"],
         first_common_event=first_event(info["events"], meta["events"]))
    first_tensor = None
    downstream = {}
    for i in range(24):
        for field in ("attn.output","ffn.pre","ffn.output"):
            key = f"{i}.{field}"
            x, y = cpu[key], ordered[key]
            diff = x.view(torch.int16) != y.view(torch.int16)
            if diff.any() and first_tensor is None:
                row, col = diff.nonzero()[0].tolist()
                first_tensor = dict(key=key, row=row, col=col, cpu=float(x[row,col]),
                                    ordered=float(y[row,col]))
            if field == "ffn.output":
                downstream[i] = int(diff.any(1).sum())
    reports, first_change, failures = [], None, 0
    for i in range(3,24):
        stats, first, bad = audit_layer(label, i, weights, cpu, ordered, verbose)
        reports.append(stats)
        failures += bad
        first_change = first_change or first
        emit("layer", case=label, ffn_output_rows_different=downstream[i], **stats)
    totals = {key:sum(r[key] for r in reports)
              for key in ("pre_rows","changed","set_changed","slots","fp64_cross","same_pre_changed")}
    emit("summary", case=label, total_rows=batch.n*21, first_saved_tensor=first_tensor,
         first_route=first_change, discrepancies=failures, **totals)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", help="case/step relative to --root")
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--rows", action="store_true")
    parser.add_argument("--sdot", action="store_true")
    parser.add_argument("--cache", action="store_true", help="save and reuse checked CPU intermediates")
    args = parser.parse_args()
    torch.manual_seed(5300)
    weights = Weights()
    config = version(weights, args.root/"inputs.json")
    if args.sdot:
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    states, prefixes = {}, {}
    errors = 0
    for item in args.records:
        case, step = item.rsplit("/",1)
        errors += audit(weights, args.root/case, int(step), config, states.setdefault(case, {}),
                        args.rows, prefixes, args.cache)
    if errors:
        raise SystemExit(f"{errors} rows require further same-input routing review")


if __name__ == "__main__":
    main()
