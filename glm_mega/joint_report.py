"""Keep joint, PP0 and PP1 decisions separate, with one row per live batch."""
import argparse
import csv
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from .budget import cases
from .timing import pipeline


def pair_interval(group):
    """One same-shape completion interval, including any switch on the fill."""
    bounds=pipeline(group)
    a,b=group
    if (bounds["peak_inflight"]!=2 or any(a[k]!=b[k] for k in ("req","d","p","y","graph"))):
        raise ValueError("missing overlap or different batch composition")
    bounds["ideal_ms"]=b["plan"]["cycle_ms"]
    bounds["delta_ms"]=bounds["interval_ms"]-bounds["ideal_ms"]
    bounds["phases"]=[r["phase"] for r in group]
    bounds["compute_overlap_ms"]=max(0,min(a["windows"]["pp1"]["end_ns"],b["windows"]["pp0"]["end_ns"])-
                                       max(a["windows"]["pp1"]["start_ns"],b["windows"]["pp0"]["start_ns"]))/1e6
    return bounds


def detail(r):
    cols=("version","batch_id","scenario","phase","graph_switch","first_graph","graph",
          "d","p","n","y","generated","first_tokens","rebuilt","prefill","generated_tps",
          "prefill_tps","correct","matches_canonical_feedback","graph_ok","forward_bytes",
          "sample_bytes","theoretical_ms","limit_ms","ms","over_ms","timing_ok","reference")
    line={k:r[k] for k in cols}
    line["ratio"]=r["ms"]/r["limit_ms"]
    line["cycle_ms"]=r["plan"]["cycle_ms"]
    line["wire_ms"]=r["plan"]["wire_ms"]
    line["forward_ms"]=r["windows"]["forward"]["ms"]
    line["feedback_ms"]=r["windows"]["feedback"]["ms"]
    stamps=r["stamps"]
    line["live_clock_pairs"]=sum(t["calibration"]["source"]=="live" for t in stamps)
    # One sender interval minus the receiver interval on the paired link.
    # Earlier archives stored the original 20 ns scale without a rate fit.
    def endpoints(t):
        if "mapped" in t:
            return t["mapped"]
        a,b=t["offsets"]
        return (a+20*t["pre"][0],a+20*t["send"][1],b+20*t["post"][0],
                b+20*t["receive"][1],a+20*t["ack"][-1])
    links=[endpoints(t) for t in stamps]
    trips=[(end-tx)-(published-rx) for _,tx,rx,published,end in links]
    line["link_roundtrip_max_ms"]=max(trips)/1e6
    line["link_roundtrip_min_ms"]=min(trips)/1e6
    for phase,i in (("pp0",1),("pp1",3),("joint",4)):
        ends=[times[i] for times in links]
        line[phase+"_finish_spread_ms"]=(max(ends)-min(ends))/1e6
    for side in ("pp0","pp1"):
        plan=r["plan"][side]
        line[side+"_dominant"]="|".join(plan["dominant"])
        for k,resource in plan["resources"].items():
            line[f"{side}_{k}_ms"]=resource["ms"]
            line[f"{side}_{k}_ranks"]="|".join(map(str,resource["ranks"]))
        line[side+"_theoretical_ms"]=plan["ms"]
        for key in ("ms","limit_ms","over_ms","timing_ok"):
            line[side+"_"+key]=r["windows"][side][key]
    line["all_passed"]=all(line[k] for k in ("timing_ok","pp0_timing_ok","pp1_timing_ok","correct","graph_ok"))
    return line


def summarize(file):
    raw=file.read_bytes()
    data=json.loads(raw)
    rows=data["reports"]
    directory=file.parent
    if sha256((directory/"libglm_mega.so").read_bytes()).hexdigest()!=data["version"]:
        raise ValueError("wrong build")
    if not rows:
        raise ValueError("no completed batch")
    lines=[detail(r) for r in rows]
    with (directory/"batches.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    names=[n for n,_,_ in cases()]
    groups=defaultdict(list)
    sweep=[r["batch_id"] for r in rows if "g1" in r]
    returned=sweep[-1] if len(sweep)>1 and rows[sweep[-1]]["scenario"]=="D1" else -1
    for r in lines:
        name=r["scenario"].removesuffix("-continuation")
        if name in names and r["batch_id"]!=returned:
            groups[name].append(r)
    main=[r for name in names for r in groups[name]]
    keys=("timing_ok","pp0_timing_ok","pp1_timing_ok","all_passed")
    def count(rs):
        return dict(n=len(rs),**{k:sum(r[k] for r in rs) for k in keys})
    complete=[n for n in names if len(groups[n])==4+(n in ("D1","C8192"))]
    worst=max(lines,key=lambda r:r["ratio"])
    g3=[r for r in rows if r["scenario"]=="G3"]
    result=dict(sha256=sha256(raw).hexdigest(),complete=data["complete"],failure=data.get("failure"),
                graphs=sorted({r["graph"] for r in rows}),
                canonical_matches=sum(r["matches_canonical_feedback"] for r in rows),
                live_clock_pairs=sum(r["live_clock_pairs"] for r in lines),
                all=count(lines),main=count(main),complete_cases=complete,
                timely={k:[n for n in complete if all(r[k] for r in groups[n])] for k in keys},
                worst=[worst[k] for k in ("batch_id","scenario","ms","limit_ms","ratio")],
                g3=[pipeline(g) for g in (g3[:3],g3[3:]) if g],
                g3_pairs=[pair_interval(g) for g in (g3[:2],g3[3:5]) if len(g)==2])
    with (directory/"table.md").open("w") as out:
        print("|用例|首次或切换 ms|三次稳态中位 ms|稳态最大 ms|上限 ms|整批及时|三项及时|整批超时批号|",file=out)
        print("|---|---:|---:|---:|---:|---:|---:|---|",file=out)
        for name in complete:
            sample=groups[name]
            steady=[r["ms"] for r in sample if r["phase"]=="steady"]
            if len(steady)!=3:
                raise ValueError(f"incomplete steady set {name}")
            bad="、".join(str(r["batch_id"]) for r in sample if not r["timing_ok"])
            total=count(sample)
            print(f'|{name}|{sample[0]["ms"]:.5f}|{median(steady):.5f}|{max(steady):.5f}|'
                  f'{sample[0]["limit_ms"]:.5f}|{total["timing_ok"]}/{len(sample)}|'
                  f'{total["all_passed"]}/{len(sample)}|{bad or "—"}|',file=out)
    (directory/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(result["all"],result["main"],result["timely"],result["worst"])


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    summarize(parser.parse_args().file)
