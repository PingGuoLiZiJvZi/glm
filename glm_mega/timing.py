"""Offline reduction of calibrated device timestamps. No host launch timing.

Use measure() once per batch, passing reference_budget() from the independent
trace, plus the device spans and actual counters for that same batch. Keep
startup, loading, compilation, reference generation and replay I/O separate.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite
from statistics import median

from .budget import DECODE, PREFILL, cases

DEV = (8, 9, 10, 11)
FRONT = (1, 3, 5, 7)


@dataclass(frozen=True)
class RankClock:
    """Calibrate a nominal 50 MHz counter from two independent idle probes.

    Each probe stores the device anchor in ns and the host minus nominal
    device time interval. The model is fixed before the batch is submitted.
    """
    initial: tuple
    current: tuple

    def rate(self):
        start,lo,hi=self.initial
        end,a,b=self.current
        if end<start or lo>hi or a>b:
            raise ValueError("invalid clock observation")
        if max(a,lo)<=min(b,hi):
            return 0.
        if end==start:
            raise ValueError("incompatible simultaneous clock samples")
        return ((a-lo)+(b-hi))/(2*(end-start))

    def ns(self,ticks):
        nominal=20*ticks
        return nominal+round((nominal-self.current[0])*self.rate())

    def bounds(self,commands):
        return (max(x.issued_ns-self.ns(x.trace[0]) for x in commands),
                min(x.received_ns-self.ns(x.trace[-1]) for x in commands))


@dataclass(frozen=True)
class Span:
    """One part of a batch on a physical card in a common ns timebase.

    pp0 includes scheduling through shard publication, pp1 starts at shard
    availability and ends at feedback publication. Joint traces also carry
    forward (through remote visibility) and feedback (through consumption
    readiness, including acknowledgements for Y=0) indexed by PP0 card.
    """
    batch_id: int
    part: str
    card: int
    start_ns: int
    end_ns: int


def _windows(scope, batch_id, spans):
    expected = (dict(pp0=FRONT, forward=FRONT, pp1=DEV, feedback=FRONT)
                if scope == "joint" else {scope: DEV})
    by_card = {}
    for span in spans:
        key = span.part, span.card
        if (span.batch_id != batch_id or key in by_card or span.end_ns < span.start_ns
                or not isinstance(span.start_ns, int) or not isinstance(span.end_ns, int)):
            raise ValueError(f"invalid or duplicate span {span}")
        by_card[key] = span
    if set(by_card) != {(k, card) for k, cards in expected.items() for card in cards}:
        raise ValueError(f"expected {expected} for {scope}")
    windows = {}
    for part, cards in expected.items():
        start = min(by_card[part, c].start_ns for c in cards)
        end = max(by_card[part, c].end_ns for c in cards)
        windows[part] = dict(start_ns=start, end_ns=end, ms=(end-start)/1e6)
    if scope == "joint":
        start = windows["pp0"]["start_ns"]
        end = windows["feedback"]["end_ns"]
        if any(w["start_ns"] < start or w["end_ns"] > end for w in windows.values()):
            raise ValueError("inconsistent PP0 schedule and feedback clocks")
        windows["joint"] = dict(start_ns=start, end_ns=end, ms=(end-start)/1e6)
    if windows[scope]["ms"] <= 0:
        raise ValueError("missing elapsed time")
    return expected, windows


def measure(plan, spans, *, scope, batch_id, version, timebase, scenario,
            phase, graph, decode, reference, prefill, generated, first_tokens,
            rebuilt=0, correct=None, first_difference=None, baseline_ms=None,
            waits_ms=None, feedback=None, next_state=None):
    """Measure an independent PP0/PP1 run or a joint batch.

    prefill and generated count only useful *deliveries* after excluding
    padding, replay, rebuild and duplicates. Correctness is supplied by the
    comparator. Unknown correctness never yields a passing batch.
    """
    if scope not in ("pp0", "pp1", "joint") or phase not in ("first", "switch", "steady"):
        raise ValueError("invalid scope or phase")
    if not version or not timebase or not reference or not scenario:
        raise ValueError("missing version, timebase, reference or scenario")
    cards, windows = _windows(scope, batch_id, spans)
    n, y, req = plan["n"], plan["y"], plan["req"]
    p = n - decode
    # A decode at the context limit still consumes one row but does not
    # sample. For ambiguous one-row prefill chunks measure_batch has the
    # exact descriptor and checks this split directly.
    terminal = sum(block == 1 and history + block == 2**20 for history, block in req)
    min_samples = max(0, decode-terminal)
    if (any(type(x) is not int or x < 0 for x in (decode, generated, first_tokens,
                                                prefill, rebuilt, graph))
            or not min_samples <= y <= len(req) or first_tokens > min(y-min_samples, generated)
            or generated-first_tokens > decode or prefill+rebuilt > p
            or decode > sum(block == 1 and history > 0 for history, block in req)
            or (scope == "pp0" and generated)):
        raise ValueError("inconsistent useful token counts")
    for name, blocks, sampled in cases():
        if scenario == name:
            expected_d = 32 if name.startswith("M") else n if name[0] in "DL" else 0
            if blocks != list(map(tuple, req)) or sampled != y or expected_d != decode:
                raise ValueError(f"budget and {name} batch composition differ")
    expected = next(b for b in (PREFILL if p else DECODE) if b >= n)
    graph_ok = graph == expected
    clock = windows[scope]
    ms = clock["ms"]
    theoretical = plan["batch_ms"] if scope == "joint" else plan[scope]["ms"]
    if not isfinite(theoretical) or theoretical <= 0:
        raise ValueError("invalid budget")
    limit = theoretical / 0.8
    timing_ok = ms <= limit
    if first_difference is not None or correct is False or not graph_ok:
        status = "mismatch"
    elif not timing_ok:
        status = "timeout"
    elif correct is not True:
        status = "unverified"
    else:
        status = "ok"
    return dict(
        batch_id=batch_id, scope=scope, version=version, cards=cards, timebase=timebase,
        scenario=scenario, phase=phase, graph=graph, expected_graph=expected, graph_ok=graph_ok,
        d=decode, p=p, n=n, y=y, req=req, reference=reference, plan=plan,
        windows=windows, **clock, waits_ms=waits_ms, theoretical_ms=theoretical,
        limit_ms=limit, over_ms=ms-limit, baseline_ms=baseline_ms,
        delta_ms=None if baseline_ms is None else ms-baseline_ms,
        timing_ok=timing_ok, status=status, correct=correct, first_difference=first_difference,
        feedback=feedback, next_state=next_state, prefill=prefill, rebuilt=rebuilt,
        generated=generated, first_tokens=first_tokens, prefill_tps=1000*prefill/ms,
        generated_tps=1000*generated/ms,
    )


def measure_batch(plan, spans, batch, **kwargs):
    """Join a protocol.Batch to a frozen plan and record its actual row order."""
    req = [[r.history, r.length] for r in batch.requests]
    if (req, batch.n, batch.y) != (plan["req"], plan["n"], plan["y"]):
        raise ValueError("actual request blocks or sample count differ from the reference")
    first = sum(r.sample and not r.decode for r in batch.requests)
    if kwargs["first_tokens"] > first or kwargs["generated"]-kwargs["first_tokens"] > batch.y-first:
        raise ValueError("delivery counters exceed the corresponding sampling rows")
    report = measure(plan, spans, batch_id=batch.batch_id, graph=batch.graph,
                     decode=sum(r.decode for r in batch.requests), **kwargs)
    report.update(requests=[(r.request_id, r.generation) for r in batch.requests],
                  row_map=batch.row_map, sample_rows=batch.sample_rows)
    return report


def summarize(reports):
    """Group one run's raw batches, keeping first/switch out of steady."""
    groups = defaultdict(list)
    seen = set()
    fields = ("version", "scope", "scenario", "graph", "d", "p", "y", "phase")
    for report in reports:
        key = report["version"], report["scope"], report["batch_id"]
        if key in seen:
            raise ValueError(f"duplicate result {key}")
        seen.add(key)
        groups[tuple(report[k] for k in fields)].append(report)
    result = []
    for key, group in groups.items():
        times = [item["ms"] for item in group]
        result.append(dict(
            zip(fields, key), samples=len(group), median_ms=median(times), max_ms=max(times),
            enough_samples=key[-1] != "steady" or len(group) >= 3,
            batches=[r["batch_id"] for r in group], ms=times,
            timeouts=[r["batch_id"] for r in group if not r["timing_ok"]],
            unresolved=[r["batch_id"] for r in group if r["status"] != "ok"],
        ))
    return result


def pipeline(reports):
    """Common wall time for consecutive joint batches, preserving overlap."""
    rows = sorted(reports, key=lambda r: r["end_ns"])
    if (not rows or any(r["scope"] != "joint" for r in rows)
            or len({(r["version"], r["timebase"]) for r in rows}) != 1
            or len({r["batch_id"] for r in rows}) != len(rows)):
        raise ValueError("expected distinct joint batches in one version and timebase")
    inflight = peak = 0
    starts = [r["start_ns"] for r in rows]
    ends = [r["end_ns"] for r in rows]
    for _, event in sorted([(t, 1) for t in starts] + [(t, -1) for t in ends]):
        inflight += event
        peak = max(peak, inflight)
    if peak > 2:
        raise ValueError("more than two overlapping batches")
    wall = (ends[-1]-min(starts))/1e6
    interval = ideal = delta = None
    if peak == 2:
        interval = (ends[-1]-ends[0])/1e6/(len(rows)-1)
        # Compare only a homogeneous steady series, since routes can still
        # change across batches. The first completion opens the sample window.
        if all(r["phase"] == "steady" and (r["d"], r["y"], r["req"]) ==
               (rows[0]["d"], rows[0]["y"], rows[0]["req"]) for r in rows):
            ideal = sum(r["plan"]["cycle_ms"] for r in rows[1:])/(len(rows)-1)
            delta = interval-ideal
    return dict(
        completion_order=[r["batch_id"] for r in rows], peak_inflight=peak, wall_ms=wall,
        latencies_ms=[r["ms"] for r in rows], fill_ms=(ends[0]-min(starts))/1e6,
        drain_ms=(ends[-1]-max(starts))/1e6, interval_ms=interval, ideal_ms=ideal,
        delta_ms=delta, generated_tps=1000*sum(r["generated"] for r in rows)/wall,
        prefill_tps=1000*sum(r["prefill"] for r in rows)/wall,
    )


def link_offsets(front, back, windows, forward, feedback):
    """Bound the relative clock offset using observations in both directions.

    All times are ns. A single translation applies to the entire trace on a
    card. Neither device durations nor the measured feedback round trip can
    change. Each live command has independent host issue/completion bounds.
    """
    if forward > feedback:
        raise ValueError("PP1 duration exceeds the observation on its sender")
    centers = [(lo+hi)//2 for lo,hi in (front,back)]
    for source in ("idle+live", "live"):
        (a,b),(c,d) = windows
        if source == "idle+live":
            a,b = max(a,front[0]),min(b,front[1])
            c,d = max(c,back[0]),min(d,back[1])
        low,high = max(forward,c-b),min(feedback,d-a)
        if a>b or c>d or low>high:
            continue
        # Project the two midpoint estimates jointly. For a short link
        # the exchange itself gives a narrower interval than either probe.
        delta = centers[1]-centers[0]
        if not low <= delta <= high:
            delta = (low+high)//2 if feedback-forward <= d-c+b-a else min(high,max(low,delta))
        base = (centers[0]+centers[1]-delta)//2
        base = min(b,d-delta,max(a,c-delta,base))
        return dict(ns=[base,base+delta],source=source,relative_ns=[low,high])
    raise ValueError(f"causality incompatible with live clock brackets {windows} {forward} {feedback}")
