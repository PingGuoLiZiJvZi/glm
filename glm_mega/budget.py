"""GLM 5.3 per-rank resource model. All times are ms.

`python -m glm_mega.budget` reproduces the *example* table only. For
measurements freeze reference_budget() using unpadded reference rows.
"""
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import isfinite
from operator import index
from random import Random

H, V, A = 4096, 154880, 2048
R = 3 * 40.377e6
C = (16 * 16 * 128 / 130 / 8) * 1e6
DECODE = (1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
PREFILL = (128, 256, 512, 1024, 2048, 4096, 8192)
OWNERS = tuple(e // 72 for e in range(288))
RESOURCES = ("compute", "hbm", "peer")


def cases():
    for n in DECODE:
        yield "D" + str(n), [(4096, 1)] * n, n
    for n in PREFILL:
        yield "M" + str(n), [(4096, 1)] * 32 + [(0, n-32)], 32
        yield "P" + str(n), [(0, n)], 1
    yield "L1", [(2**20-2, 1)], 1
    yield "L4", [(2047, 1), (2048, 1), (2050, 1), (131072, 1)], 4
    yield "C8192", [(0, 8192)], 0


def _integers(row):
    if hasattr(row, "tolist"):
        row = row.tolist()
    return tuple(index(x) for x in row)


def layer_load(rows, owners=None):
    """Count (unique experts, hits) per rank for one unpadded [N,8] layer."""
    owner = OWNERS if owners is None else _integers(owners)
    if len(owner) != 288 or any(owner.count(r) != 72 for r in range(4)):
        raise ValueError("expected one owner per expert, 72 experts per rank")
    if hasattr(rows, "tolist"):
        rows = rows.tolist()
    hits = [0] * 4
    seen = [set() for _ in hits]
    for i, row in enumerate(rows):
        ids = _integers(row)
        if len(ids) != 8 or len(set(ids)) != 8 or min(ids) < 0 or max(ids) >= 288:
            raise ValueError(f"row {i}: invalid Top-8 {ids}")
        for expert in ids:
            r = owner[expert]
            hits[r] += 1
            seen[r].add(expert)
    return tuple((len(ids), h) for ids, h in zip(seen, hits))


def old_positions(req, selected):
    """Compute one DSA layer's J from a stream of N logical KV index rows.

    Rows are in request order and carry *positions*, not pool or page IDs.
    Each row contains whole selected pools plus the mandatory causal tail.
    """
    rows = iter(selected)
    total = 0
    for history, block in req:
        touched = set()
        for a in range(history + 1, history + block + 1):
            row = next(rows, None)
            if row is None:
                raise ValueError("missing DSA selection")
            indices = _integers(row)
            pools, tail = divmod(a, 4)
            size = 4 * min(512, pools) + tail
            valid = set(indices[:size])
            if (len(valid) != size or min(valid) < 0 or max(valid) >= a
                    or any(x != -1 for x in indices[size:])
                    or not valid.issuperset(range(a-tail, a))
                    or len({x // 4 for x in valid}) != min(512, pools) + bool(tail)):
                raise ValueError(f"invalid DSA selection at position {a-1}")
            touched.update(x for x in valid if x < history)
        total += len(touched)
    if next(rows, None) is not None:
        raise ValueError("extra DSA selection rows")
    return total


@lru_cache(None)
def example_load(layer, n):
    """Section 5 deterministic illustration. Never used as reference counts."""
    rng = Random(5300 + layer)
    count = [0] * 288
    for _ in range(n):
        for e in rng.sample(range(288), 8):
            count[e] += 1
    return tuple((sum(x > 0 for x in a), sum(a))
                 for a in (count[k:k+72] for k in range(0, 288, 72)))


@dataclass
class Work:
    fp: int = 0
    int8: int = 0
    hbm: int = 0
    peer: int = 0

    def add(self, w, f=0, i=0, c=0):
        self.hbm += w
        self.fp += f
        self.int8 += i
        self.peer += c

    def ms(self):
        return self.fp / 280e9 + self.int8 / 560e9, self.hbm / 800e6, self.peer / R


def _work(req, y, load, old, stage=None):
    # Keep the arithmetic and summation order of 验收与性能指标.md §5.
    req = [_integers(pair) for pair in req]
    y = index(y)
    n = sum(p for L, p in req)
    if not (1 <= len(req) <= 64 and 0 <= y <= len(req) and n <= 8192
            and all(0 <= L < L+p <= 2**20 for L, p in req)):
        raise ValueError("invalid batch")
    if stage not in (None, 0, 1):
        raise ValueError("stage must be 0, 1 or None")
    known = all(L == 0 or L+p <= 2048 or (p == 1 and L%4 != 3) for L, p in req)
    if old is None and (load is not example_load or not known):
        raise ValueError("DSA old position counts required")
    x, z = 2*H*n, 41040*n
    g = s = pool = tail = j0 = states = 0
    for L, p in req:
        states += 1 + (L > 0)
        pool += (L+p)//4
        tail += L%4 + (L+p)%4
        j0 += min(L//4, 512)*4 + L%4
        for a in range(L+1, L+p+1):
            g += a//4
            s += 4*min(a//4, 512) + a%4

    w_hc = 4*(24*4*H + 24 + 3) + 2*H
    pre = 2*4*H*24 + 2*4*H + 7*H + 4*H + 20*2*4*8
    post = 36*H
    ki = H*(3*A+16+2*128) + 2*128*A
    kr = 4*16*128**2 + 2*3*3*A
    qa = H*(1536+512) + 1536*4096
    ix = 1536*4096 + H*(128+128+32)
    kv = 512*16*(256+256)

    def mlp(card, width, u, hits):
        a = 3*H*width
        card.add(u*(a+4*(2*width+H)), 2*width*hits, 2*a*hits)

    pp0, pp1 = [[Work() for _ in range(4)] for _ in range(2)]
    for card in pp0:
        card.add(x)
    for card in pp1:
        card.add(0, (post+4*H)*n, c=3*z//4)
        if y:
            card.add(2*H*(V//4)+2*H, y*(2*H*(V//4)+4*H), c=24*y)

    for layer in range(45):
        if stage is not None and (layer >= 24) != stage:
            continue
        cards = pp0 if layer < 24 else pp1
        if layer >= 3:
            ranks = [_integers(pair) for pair in load(layer, n)]
            if (len(ranks) != 4 or sum(h for u, h in ranks) != 8*n
                    or any(not (0 <= u <= min(72, h) and h <= u*n) for u, h in ranks)):
                raise ValueError(f"layer {layer}: inconsistent expert counts")
        if layer%4 == 3:
            j = j0 if old is None else index(old[layer])
            if not 0 <= j <= min(s, sum(L for L, p in req)) or (known and j != j0):
                raise ValueError(f"layer {layer}: inconsistent old position count {j}")

        reads = 1 if layer == 0 else 2
        out = z//4 if layer == 23 else (0 if layer == 44 else z)
        for r, card in enumerate(cards):
            card.add(2*w_hc + reads*z, n*(2*pre + reads*post))
            card.add(z+out, c=3*x)
            if layer%4 != 3:
                card.add(2*(ki+A*H), 2*n*(ki+A*H))
                card.add(kr*states + 2*3*A*4 + 4*(16+A) + 2*128,
                         n*(7*16*128**2 + 2*A + 2*3*A*4))
            else:
                card.add(qa + 4*(1536+512+4096) + 2*(1536+512), i=2*n*qa)
                card.add(2*ix + 4*(4*128+2*128) + 256*pool + 1024*tail,
                         2*n*ix + (2*128+2)*32*g)
                card.add(2*kv + 1024*(n+j), 2*n*kv + (4*512+4)*16*s)
                card.add(H*4096 + 4*H, i=2*n*H*4096)
            if layer < 3:
                mlp(card, 3072, 1, n)
            else:
                u, h = ranks[r]
                card.add(2*H*288 + 4*288, 2*n*H*288 + 2*H*h)
                mlp(card, 512, 1, n)
                mlp(card, A, u, h)
    return pp0, pp1


def stage_work(req, y, load, old):
    return _work(req, y, load, old)


def resource_ms(cards):
    return tuple(max(col) for col in zip(*(card.ms() for card in cards)))


def _wire(n, y):
    return (41040*n + 4*y) / C + 12*y / R


def budget(req, y, load, old):
    stages = stage_work(req, y, load, old)
    a, b = (max(resource_ms(cards)) for cards in stages)
    wire = _wire(sum(p for L, p in req), y)
    return a, b, wire, a+b+wire, max(a, b, wire)


def _stage_summary(cards):
    resources = {}
    for name, col in zip(RESOURCES, zip(*(card.ms() for card in cards))):
        peak = max(col)
        resources[name] = {"ms": peak, "ranks": [i for i, t in enumerate(col) if t == peak]}
    ms = max(v["ms"] for v in resources.values())
    return dict(work=[asdict(c) for c in cards], resources=resources,
                dominant=[k for k, v in resources.items() if v["ms"] == ms],
                ms=ms, limit_ms=ms/0.8)


def reference_budget(req, y, routes, old, owners=None, *, stage=None):
    """Freeze per-layer counters, rank work, peaks and unrounded limits.

    routes[layer] is [N,8], old[layer] is J, owners[layer] maps all 288
    expert IDs to ranks. Omit owners for contiguous 72-expert placement.
    stage=0 or 1 consumes only that stage's trace and cannot yield Tbatch.
    """
    req = [list(_integers(pair)) for pair in req]
    y = index(y)
    n = sum(p for L, p in req)
    loads = {}

    def load(layer, n):
        if len(routes[layer]) != n:
            raise ValueError(f"layer {layer}: expected {n} effective rows")
        loads[layer] = layer_load(routes[layer], None if owners is None else owners[layer])
        return loads[layer]

    stages = _work(req, y, load, old, stage)
    result = dict(req=req, n=n, y=y, load=loads,
                  old={l: index(old[l]) for l in loads if l%4 == 3})
    for i in (0, 1):
        if stage is None or stage == i:
            result[f"pp{i}"] = _stage_summary(stages[i])
    if stage is None:
        a, b = result["pp0"]["ms"], result["pp1"]["ms"]
        wire = _wire(n, y)
        result.update(wire_ms=wire, batch_ms=a+b+wire, batch_limit_ms=(a+b+wire)/0.8,
                      cycle_ms=max(a, b, wire))
    for name, blocks, sampled in cases():
        if req == [list(r) for r in blocks] and y == sampled:
            a, b, wire, batch, cycle = budget(blocks, y, example_load, None)
            example = {"pp0": a, "pp1": b, "batch": batch, "cycle": cycle, "wire": wire}
            times = {k: result[k]["ms"] for k in ("pp0", "pp1") if k in result}
            if stage is None:
                times.update({k: result[f"{k}_ms"] for k in ("batch", "cycle", "wire")})
            result.update(example=name, delta_example_ms={k: v-example[k] for k, v in times.items()})
            break
    return result


def knee(times):
    """G4. Input maps feasible effective N to whole-batch latency in ms."""
    points = sorted(times.items())
    if not points or any(not 1 <= index(n) <= 8192 or not isfinite(t) or t <= 0
                         for n, t in points):
        raise ValueError("expected positive times for feasible batches")
    rates = [1000*n/t for n, t in points]
    dn, dq = points[-1][0]-points[0][0], rates[-1]-rates[0]
    curve = []
    for i, ((n, ms), q) in enumerate(zip(points, rates)):
        gap = (q-rates[0])/dq - (n-points[0][0])/dn if dq > 0 else 0.0
        gain = (q-rates[i-1])/(n-points[i-1][0]) if i else None
        curve.append(dict(n=n, ms=ms, q=q, gap=gap, marginal_gain=gain))
    best = max(curve, key=lambda pt: pt["gap"])
    bent = best["gap"] > 1e-12
    if not bent:
        best = max(curve, key=lambda pt: pt["q"])
    return dict(n=best["n"], q=best["q"], gap=best["gap"], knee=bent, curve=curve)


def example_table():
    def pair(t):
        return f"{t:.4f} / {t/0.8:.4f}"

    for name, req, y in cases():
        a, b, wire, batch, cycle = budget(req, y, example_load, None)
        yield f"| {name} | {pair(a)} | {pair(b)} | {wire:.5f} | {pair(batch)} | {cycle:.4f} |"


if __name__ == "__main__":
    print(*example_table(), sep="\n")
