"""Resolve FP32 ties and projection-order swaps from a completed score_audit.

This is a separate single-device run. It never uses a Mega-Kernel result to
generate a projection, a score, the stable ranking or the output weights.
"""
import argparse
import ctypes
import json
from pathlib import Path

from safetensors import safe_open
import torch

from .device import mapping
from .ordered import div, exp, router_linear
from .score_audit import detail, top
from .snapshot import compare, describe
from .weights import PREFIX, Weights


def pending(log, canonical=None):
    selected, complete, cleared = {}, {}, set()
    for line in log.read_text().splitlines():
        if not line.startswith("{"):
            continue
        row = json.loads(line)
        kind = row["kind"]
        label = row["case"]
        if kind == "summary":
            if label in complete:
                raise ValueError("multiple audits for one case")
            complete[label] = row["discrepancies"]
        if kind not in ("row", "explained_fp32_tie"):
            continue
        key = label, row["layer"], row["row"]
        if kind == "explained_fp32_tie":
            cleared.add(key)
        elif row["mismatch"]:
            if "cpu64" in row["mismatch"] and key not in cleared:
                if canonical is None:
                    raise ValueError(f"{key} needs a separate canonical CPU investigation")
                canonical[key] = row["critical"]
            if set(row["mismatch"]) - {"cpu64"}:
                selected[key] = row["critical"]
    outstanding = set(selected).union(canonical or {})
    if not complete or set(k[0] for k in outstanding)-complete.keys():
        raise ValueError("incomplete score audit")
    for label, n in complete.items():
        if sum(case == label for case, _, _ in outstanding) != n:
            raise ValueError(f"{label} discrepancy count mismatch")
    return selected


def check_cpu(weights, root, label, layer, rows):
    """Reproduce FP32 at each rounding point, including the bias addition."""
    case, step = label.split("/")
    with safe_open(root/case/f"{step}.safetensors",framework="pt") as f:
        meta = json.loads(f.metadata()["record"])
    key = f"{layer}."
    with safe_open(root/case/f"score-cpu-{step}.safetensors",framework="pt") as f:
        x = f.get_tensor(key+"ffn.pre")
    if describe(x) != meta["events"][key+"ffn.pre"]:
        raise ValueError(f"{label} stale canonical activation")
    name = f"{PREFIX}layers.{layer}.mlp.gate."
    w, bias = weights[name+"weight"], weights[name+"e_score_correction_bias"]
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(meta["config"]["threads"])
        logits = x.float() @ w.float().T
        raw = logits.sigmoid()
        scores = raw + bias.float()
        ids = top(scores)[:,:8].contiguous()
        p = raw.gather(1, ids)
        prob = 2.5 * (p / p.sum(1, keepdim=True))
        for field, value in (("scores",scores), ("ids",ids), ("probs",prob)):
            if describe(value) != meta["events"][key+"gate."+field]:
                raise ValueError(f"{label} canonical {layer} gate.{field} differs")
        precise = (x.double() @ w.double().T).sigmoid() + bias.double()
    finally:
        torch.set_num_threads(threads)
    ranked = top(precise)
    for row, critical in rows.items():
        a, b = ids[row].tolist(), ranked[row,:8].tolist()
        if a != critical["cpu32"]["ids"] or b != critical["cpu64"]["ranked"][:8] or a == b:
            raise ValueError(f"{label} stale CPU audit")
        if any(left!=right and scores[row,left]!=scores[row,right]
               for left,right in zip(a,b,strict=True)):
            # The full CPU GEMM above has already reproduced the recorded
            # scores, normalized weights and stable IDs byte for byte.
            if set(a)!=set(b):
                proof=projection_cutoff(x,w,bias,logits,scores,ids,row,critical,canonical=True)
                # score_audit replayed every canonical FFN and all its SDOT
                # projections. Bind the actual consumer to this input too.
                with safe_open(root/case/f"score-cpu-{step}.safetensors",framework="pt") as f:
                    output=describe(f.get_tensor(key+"ffn.output"))
                if output!=meta["events"][key+"ffn.output"]:
                    raise ValueError(f"{label} stale canonical FFN output")
                print(json.dumps(dict(case=label,layer=layer,row=row,
                                      canonical_cutoff=proof,downstream=output)),flush=True)
                continue
            swaps=projection_swap(x,w,bias,logits,scores,ids,row,critical,canonical=True)
            print(json.dumps(dict(case=label,layer=layer,row=row,
                                  canonical_projection_swaps=swaps)),flush=True)
            continue
        pairs = []
        for left,right in zip(a,b,strict=True):
            if left == right:
                continue
            pair=[left,right]
            pairs.append(dict(ids=pair,logits=logits[row,pair].tolist(),
                              sigmoid=raw[row,pair].tolist(),bias=bias[pair].tolist(),
                              scores=scores[row,pair].tolist(),fp64=precise[row,pair].tolist()))
        print(json.dumps(dict(case=label,layer=layer,row=row,canonical_ties=pairs)),flush=True)


def projection_swap(x, weight, bias, logits, scores, ids, row, critical, *, canonical=False):
    """Prove a change inside Top-8 at the projection, before the sigmoid.

    Call only after reproducing every native logit, stable ID and normalized
    weight. Keep the downstream calculation identical in both FP64 rankings.
    A changed set or an unresolved sigmoid/bias change needs separate review.
    """
    precise = x[row].double() @ weight.double().T
    projected = logits[row].double()
    pairs = []
    actual = ids[row].tolist()
    exact64 = precise.sigmoid()+bias.double()
    from32 = projected.sigmoid()+bias.double()
    original = top(exact64[None])[0].tolist()
    rescored = top(from32[None])[0].tolist()
    name = "cpu64" if canonical else "ordered64"
    if original!=critical[name]["ranked"]:
        raise ValueError(f"unreproduced {name} ranking at row {row}")
    if canonical:
        rank = top(scores[row:row+1])[0]
        record = critical["cpu32"]
        if (rank.tolist()!=record["ranked"] or scores[row,rank].tolist()!=record["scores"]
                or actual!=record["ids"]):
            raise ValueError(f"stale canonical scores at row {row}")
    elif (rescored!=critical["ordered_logits64"]["ranked"]
          or actual!=critical["cpu_on_ordered_logits32"]["ranked"][:8]):
        raise ValueError(f"unreproduced ordered projection at row {row}")
    high = original[:8]
    if sorted(actual)!=sorted(high) or actual==high or actual!=rescored[:8]:
        raise ValueError(f"not an isolated projection-order swap at row {row}")
    for i,a in enumerate(actual):
        for b in actual[i+1:]:
            if high.index(a)<high.index(b):
                continue
            pair=[a,b]
            exact=exact64[pair]
            rounded=from32[pair]
            if not (exact[0]<exact[1] and rounded[0]>rounded[1]
                    and scores[row,a]>scores[row,b]):
                raise ValueError(f"unresolved order reversal at row {row} experts {pair}")
            pairs.append(dict(ids=pair,logit64=precise[pair].tolist(),
                              logit32=projected[pair].tolist(),bias=bias[pair].tolist(),
                              score64=exact.tolist(),rescored64=rounded.tolist(),
                              actual32=scores[row,pair].tolist()))
    if not pairs:
        raise ValueError("no projection-order change")
    return pairs


def projection_cutoff(x, weight, bias, logits, scores, ids, row, critical, *, canonical=False):
    """Isolate a strict 8/9 crossing. The caller must also replay the expert layer."""
    exact=x[row].double() @ weight.double().T
    rounded=logits[row].double()
    before=exact.sigmoid()+bias.double()
    after=rounded.sigmoid()+bias.double()
    high=top(before[None])[0].tolist()
    native=top(scores[row:row+1])[0].tolist()
    source="cpu64" if canonical else "ordered64"
    if (high!=critical[source]["ranked"] or native!=high[:7]+high[7:9][::-1]
            or native[:8]!=ids[row].tolist() or native!=top(after[None])[0].tolist()):
        raise ValueError(f"unresolved Top-8 set at row {row}")
    if canonical:
        record=critical["cpu32"]
        if (native!=record["ranked"] or native[:8]!=record["ids"] or
                scores[row,native].tolist()!=record["scores"]):
            raise ValueError(f"stale canonical cutoff at row {row}")
    elif (native!=critical["ordered_logits64"]["ranked"]
          or native!=critical["cpu_on_ordered_logits32"]["ranked"]):
        raise ValueError(f"unreproduced ordered cutoff at row {row}")
    a,b=native[7:9]
    if not (before[a]<before[b] and after[a]>after[b] and scores[row,a]>scores[row,b]):
        raise ValueError(f"non-strict cutoff at row {row}")
    pair=[a,b]
    return dict(ids=pair,logit64=exact[pair].tolist(),logit32=rounded[pair].tolist(),
                bias=bias[pair].tolist(),score64=before[pair].tolist(),
                rescored64=after[pair].tolist(),actual32=scores[row,pair].tolist())


def exp_tie_break(logits, bias, cpu_exp, native_exp, scores, ids, critical):
    """Check a tied CPU re-score resolved by the rounded exponential.

    Both FP64 rankings must agree. A single adjacent pair is tied on CPU.
    Either the native ranking agrees with stable CPU ordering inside the
    set, or the native ranking restores the FP64 order at the 8/9 cutoff.
    """
    high=critical["ordered64"]["ranked"]
    native=top(scores[None])[0].tolist()
    cpu=1/(1+cpu_exp)+bias
    replay=1/(1+native_exp)+bias
    cpu_record=critical["cpu_on_ordered_logits32"]
    ranked=top(cpu[None])[0].tolist()
    cutoff=native==high and ranked==high[:7]+high[7:9][::-1]
    diff=[i for i,(a,b) in enumerate(zip(high,ranked,strict=True)) if a!=b]
    if (len(diff)!=2 or diff[1]!=diff[0]+1
            or (not cutoff and (diff[1]>=8 or native!=ranked))
            or high!=critical["ordered_logits64"]["ranked"]
            or high!=top((logits.double().sigmoid()+bias.double())[None])[0].tolist()
            or native[:8]!=ids.tolist() or ranked!=cpu_record["ranked"]
            or cpu[ranked].tolist()!=cpu_record["scores"]):
        raise ValueError("unisolated exponential ranking change")
    i,j=diff
    a,b=native[i],native[j]
    pair=[a,b]
    exact=(-logits[pair].double()).exp()
    if ([high[j],high[i]]!=[ranked[i],ranked[j]] or ranked[i]>=ranked[j]
            or cpu[a]!=cpu[b] or not scores[a]>scores[b]
            or torch.equal(cpu_exp[pair],native_exp[pair])
            or not torch.equal(exact.float(),native_exp[pair])
            or not torch.equal(replay[pair],scores[pair])):
        raise ValueError("native exponential does not reproduce the strict order")
    return dict(ids=pair,logits=logits[pair].tolist(),bias=bias[pair].tolist(),
                exp64=exact.tolist(),cpu_exp=cpu_exp[pair].tolist(),
                native_exp=native_exp[pair].tolist(),cpu_scores=cpu[pair].tolist(),
                native_scores=scores[pair].tolist())


def replay_experts(weights, path, x, layer):
    """Use the original full batch through grouping, quantization, merge and TP4."""
    from .check_moe import moe
    from .int_mm import DotProduct
    with safe_open(path,framework="pt") as f:
        events=json.loads(f.metadata()["record"])["events"]
        expected=f.get_tensor(f"{layer}.ffn.output")
    def w(key,r):
        return weights.get(f"{PREFIX}layers.{layer}."+key,r,runtime=True)
    checked=set()
    def verify(key,value,r):
        name=f"{r}.{layer}.{key}"
        if name in checked or describe(value)!=events[name]:
            raise ValueError(f"expert replay mismatch at {name}")
        checked.add(name)
    for r in range(4):
        verify("ffn.pre",x,r)
    with DotProduct() as backend:
        y=sum(moe(x,w,r,verify,linear=router_linear,exp=exp,div=div).float()
              for r in range(4)).bfloat16()
    if not backend.calls:
        raise ValueError("no integer expert projections")
    compare(path.name,layer,"replayed ffn.output",expected,y)
    for r in range(4):
        verify("ffn.output",y,r)
    return dict(events=len(checked),sdot=backend.calls,output=describe(y))


def check(weights, root, label, layer, rows):
    case, step = label.split("/")
    with safe_open(root/case/f"ordered-{step}.safetensors", framework="pt") as f:
        x, saved, ids, prob = (f.get_tensor(f"{layer}.{field}")
                               for field in ("ffn.pre", "router", "ids", "prob"))
    name = f"{PREFIX}layers.{layer}.mlp.gate."
    w, bias = weights[name+"weight"], weights[name+"e_score_correction_bias"]
    logits = router_linear(x, w)
    compare(label, layer, "router", saved, logits)
    native_exp=exp(-logits)
    p = div(torch.ones_like(logits), 1 + native_exp)
    scores = p + bias
    order = top(scores)
    compare(label, layer, "stable Top-8", ids, order[:, :8].int())
    values = p.gather(1, order[:, :8])
    total = torch.zeros(len(x), 1)
    for i in range(8):
        total += values[:, i:i+1]
    compare(label, layer, "prob", prob, 2.5*(values/total))
    replay=None
    for row, critical in rows.items():
        real = detail(ids, order, scores, row)
        if real["ids"] != critical["ordered64"]["ids"]:
            raise ValueError(f"{label} stale audit")
        high=critical["ordered64"]["ranked"]
        if (real["ranked"]==high and high[7]>high[8] and
                critical["cpu_on_ordered_logits32"]["ranked"]==high[:7]+high[7:9][::-1]):
            proof=exp_tie_break(logits[row],bias,(-logits).exp()[row],native_exp[row],
                                scores[row],ids[row],critical)
            if replay is None:
                replay=replay_experts(weights,root/case/f"ordered-{step}.safetensors",x,layer)
            print(json.dumps(dict(case=label,layer=layer,row=row,
                                  exponential_cutoff=proof,downstream=replay,**real)),flush=True)
            continue
        if any(a!=b and scores[row,a]!=scores[row,b] for a,b in zip(
                real["ids"],critical["ordered64"]["ranked"][:8],strict=True)):
            if set(real["ids"])!=set(critical["ordered64"]["ranked"][:8]):
                proof=projection_cutoff(x,w,bias,logits,scores,ids,row,critical)
                if replay is None:
                    replay=replay_experts(weights,root/case/f"ordered-{step}.safetensors",x,layer)
                print(json.dumps(dict(case=label,layer=layer,row=row,
                                      projection_cutoff=proof,downstream=replay,**real)),flush=True)
                continue
            if critical["ordered64"]["ranked"]==critical["ordered_logits64"]["ranked"]:
                proof=exp_tie_break(logits[row],bias,(-logits).exp()[row],native_exp[row],
                                    scores[row],ids[row],critical)
                if replay is None:
                    replay=replay_experts(weights,root/case/f"ordered-{step}.safetensors",x,layer)
                print(json.dumps(dict(case=label,layer=layer,row=row,
                                      exponential=proof,downstream=replay,**real)),flush=True)
                continue
            projection = projection_swap(x,w,bias,logits,scores,ids,row,critical)
            print(json.dumps(dict(case=label,layer=layer,row=row,
                                  projection_swaps=projection,**real)),flush=True)
            continue
        swaps = []
        for src in ("ordered64", "ordered_logits64", "cpu_on_ordered_logits32"):
            for j,(a,b) in enumerate(zip(real["ids"],critical[src]["ranked"][:8],strict=True)):
                if a == b:
                    continue
                if scores[row,a] != scores[row,b]:
                    raise ValueError(f"{label} layer {layer} row {row} slot {j} differs outside a tie")
                swaps.append((src,j,a,b,float(scores[row,a])))
        if not swaps:
            raise ValueError("no tie to resolve")
        print(json.dumps(dict(case=label,layer=layer,row=row,swaps=swaps,**real)), flush=True)
    return scores, order


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    args = parser.parse_args()
    canonical = {}
    data = pending(args.log,canonical)
    weights = Weights()
    for label, layer in sorted({key[:2] for key in canonical}):
        rows = {row:v for (case,i,row),v in canonical.items() if (case,i)==(label,layer)}
        check_cpu(weights,args.root,label,layer,rows)
    if not data:
        print("no ordered ties pending")
        return
    import torch_npu
    torch.npu.set_device(0)
    if mapping(ctypes.CDLL("libascendcl.so")) not in ([8],[9]):
        raise ValueError("single development card required")
    for label, layer in sorted({key[:2] for key in data}):
        rows = {row:v for (case,i,row),v in data.items() if (case,i)==(label,layer)}
        check(weights,args.root,label,layer,rows)


if __name__ == "__main__":
    main()
