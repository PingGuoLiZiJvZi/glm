"""Summarize one resident stage, retaining each original timing decision."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import median


def finish_wait(row):
    """Time between the first completed rank and arrival of all four.

    Include uncertainty in the per-rank offsets. This is one terminal wait
    within the existing wall clock. It does not isolate the TP barriers.
    """
    intervals = []
    for detail, (lo, hi) in zip(row["detail"], row["clock"], strict=True):
        if detail["rank"] != len(intervals) or lo > hi:
            raise ValueError("unordered rank or invalid calibration")
        ns = 20 * detail["interval"][-1]
        intervals.append((ns+lo, ns+hi))
    if len(intervals) != 4:
        raise ValueError("expected four completion stamps")
    times = [(a+b)//2 for a,b in intervals]
    if max(times) != row["end_ns"]:
        raise ValueError("completion does not match the wall clock")
    lower = max(0, max(a for a,b in intervals) - min(b for a,b in intervals))
    upper = max(b-c for i,(a,b) in enumerate(intervals)
                for j,(c,d) in enumerate(intervals) if i != j)
    return ((max(times)-min(times))/1e6,lower/1e6,upper/1e6,
            "|".join(str(i) for i,t in enumerate(times) if t==max(times)))


def batch_table(data, output):
    """Preserve unrounded limits and every individual decision in a portable table."""
    columns = ("version","batch_id","scenario","phase","first_graph","graph_switch",
               "graph","d","p","y","rebuilt","prefill","prefill_tps","generated",
               "correct","graph_ok","ms","theoretical_ms","limit_ms","over_ms",
               "timing_ok","status","baseline_ms","delta_ms","reference")
    scope = data["reports"][0]["scope"]
    if scope=="pp1":
        columns+=("first_tokens","generated_tps")
    writer = csv.writer(output)
    resources = ("compute","hbm","peer")
    writer.writerow([*columns,"ratio","dominant",*(k+s for k in resources for s in ("_ms","_ranks")),
                     "finish_wait_ms","finish_wait_low_ms","finish_wait_high_ms","last_ranks"])
    for r in data["reports"]:
        plan = r["plan"][scope]
        if (scope not in ("pp0","pp1") or r["scope"] != scope or r["limit_ms"] != plan["ms"]/0.8
                or r["timing_ok"] != (r["ms"] <= r["limit_ms"])
                or r["over_ms"] != r["ms"] - r["limit_ms"]):
            raise ValueError(f"inconsistent batch {r['batch_id']}")
        resource_values = []
        for name in resources:
            cost = plan["resources"][name]
            resource_values.extend([cost["ms"], "|".join(map(str,cost["ranks"]))])
        writer.writerow([*(r[k] for k in columns), r["ms"]/r["limit_ms"],
                         "|".join(plan["dominant"]), *resource_values, *finish_wait(r)])


def summarize(data):
    groups=defaultdict(list)
    scope=data["reports"][0]["scope"]
    for r in data["reports"]:
        if scope not in ("pp0","pp1") or r["scope"]!=scope or r["limit_ms"]!=r["plan"][scope]["ms"]/0.8:
            raise ValueError(f"unexpected scope or budget in batch {r['batch_id']}")
        if r["timing_ok"]!=(r["ms"]<=r["limit_ms"]):
            raise ValueError(f"timing decision inconsistent in batch {r['batch_id']}")
        # The two natural rounds share a scenario name, but have distinct work.
        key=(r["scenario"],r["d"],r["p"],r["y"],r["graph"],r["limit_ms"])
        groups[key].append(r)
    print("|场景|D/P/Y|图|首批 ms|稳态次数|稳态中位 ms|稳态最大 ms|稳态差值 ms|上限 ms|时延达标/总批|全部通过/总批|超时批号|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for (name,d,p,y,graph,limit),rows in groups.items():
        steady=[r for r in rows if r["phase"]=="steady"]
        mids=[r["ms"] for r in steady]
        old=[r["baseline_ms"] for r in steady if r.get("baseline_ms") is not None]
        delta=f"{median(mids)-median(old):+.4f}" if mids and len(old)==len(mids) else "—"
        mid=f"{median(mids):.4f}" if mids else "—"
        maximum=f"{max(mids):.4f}" if mids else "—"
        failed=[str(r["batch_id"]) for r in rows if not r["timing_ok"]]
        passed=sum(r["status"]=="ok" for r in rows)
        print(f"|{name}|{d}/{p}/{y}|{graph}|{rows[0]['ms']:.4f}|{len(steady)}|{mid}|{maximum}|{delta}|"
              f"{limit:.4f}|{len(rows)-len(failed)}/{len(rows)}|{passed}/{len(rows)}|{','.join(failed) or '—'}|")
    for r in data["reports"]:
        if not r["correct"] or not r["graph_ok"]:
            print(f"批 {r['batch_id']} 正确性或选图失败，{r['first_difference']}")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report",type=Path)
    parser.add_argument("--batches",type=Path,help="export all measured PP0 batches as CSV")
    args=parser.parse_args()
    data=json.loads(args.report.read_text())
    summarize(data)
    if args.batches:
        with args.batches.open("x", newline="") as out:
            batch_table(data,out)
