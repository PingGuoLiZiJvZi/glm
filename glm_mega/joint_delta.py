"""Compare whole campaigns by actual joint inputs, with no best-of-batch selection."""
import argparse
from collections import defaultdict,deque
import csv
from hashlib import sha256
import json
from pathlib import Path

from .joint_report import detail


def read_run(path):
    data=json.loads(path.read_bytes())
    if (not data["complete"] or not data["full"] or not data["reports"] or
        sha256((path.parent/"libglm_mega.so").read_bytes()).hexdigest()!=data["version"]):
        raise ValueError(f"incomplete run or mismatched library {path}")
    return data["reports"]


def binding(r):
    return tuple(Path(r["reference"]).parts[-2:]), json.dumps(
        [r[k] for k in ("req","y","requests","row_map","feedback","matches_canonical_feedback")],
        sort_keys=True)


def previous(r):
    # Recover the independent handoff for precisely the same input stream.
    # A new prompt order can change its work and its final sample. Never
    # project the old plan or old output onto the new measured result.
    if "prompt" not in r:
        return r
    ref=r["prompt"]
    return dict(r,plan=ref["original_plan"],feedback=ref["original_feedback"],
                matches_canonical_feedback=ref["original_canonical"])


def key(r):
    # Dynamic G4 decisions are compared only for an identical filled block.
    r=previous(r)
    return (binding(r),r["scenario"],r["graph"],r["graph_switch"],r["first_graph"],
            r["timebase"],json.dumps([r[k] for k in ("cards","plan")],sort_keys=True))


def score(rows):
    if not all(r["correct"] and r["graph_ok"] for r in rows):
        raise ValueError("unresolved reference or graph")
    return (sum(r["timing_ok"] for r in rows),-max(r["ms"]/r["limit_ms"] for r in rows))


def compare(file,baseline=None):
    rows=read_run(file)
    prior=read_run(baseline) if baseline else []
    old=defaultdict(deque)
    for r in prior:
        old[key(r)].append(r)
    handoff=Path("build/baseline-7d585639-flow/pp1-7d585639-flow.json")
    reference=json.loads(handoff.read_bytes())["reports"]
    verified={binding(r):r["batch_id"] for r in reference}
    diffs=[]
    paired=[]
    for row in rows:
        link=binding(previous(row))
        if link not in verified:
            raise ValueError(f"unresolved PP1 reference at {row['batch_id']}")
        entry=dict(batch=row["batch_id"],scenario=row["scenario"],phase=row["phase"],
                   ordered_pp1_batch=verified[link],canonical=row["matches_canonical_feedback"],
                   handoff_sample_match=binding(row)==link,updated_prompt="prompt" in row,
                   reference_batch=row.get("bitwise_reference_batch"),ms=row["ms"])
        if old[key(row)]:
            other=old[key(row)].popleft()
            paired.append((other,row))
            entry.update(baseline_batch=other["batch_id"],baseline_ms=other["ms"],
                         baseline_limit_ms=other["limit_ms"],limit_ms=row["limit_ms"],
                         delta_limit_ms=row["limit_ms"]-other["limit_ms"],
                         same_feedback=row["feedback"]==other["feedback"],
                         delta_ms=row["ms"]-other["ms"])
            for part in ("pp0","forward","pp1","feedback"):
                entry["delta_"+part+"_ms"]=row["windows"][part]["ms"]-other["windows"][part]["ms"]
            entry.update(joint_gained=int(row["timing_ok"])-int(other["timing_ok"]),
                         all_gained=int(detail(row)["all_passed"])-int(detail(other)["all_passed"]))
        diffs.append(entry)
    with (file.parent/"comparison.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=dict.fromkeys(k for d in diffs for k in d))
        writer.writeheader()
        writer.writerows(diffs)
    result=dict(reference=handoff.name,reference_matches=sum(x["handoff_sample_match"] for x in diffs),
                updated_prompts=sum(x["updated_prompt"] for x in diffs),
                canonical_matches=sum(x["canonical"] for x in diffs),
                linked_comparisons=sum(x["reference_batch"] is not None for x in diffs),
                samples=len(rows),paired=len(paired),score=score(rows))
    if baseline and paired:
        before,after=zip(*paired)
        left,right=score(before),score(after)
        result.update(baseline=baseline.name,before=left,after=right,
                      retained=(file if right>left else baseline).name,
                      excluded=[x["batch"] for x in diffs if "baseline_batch" not in x])
    (file.parent/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file",type=Path)
    parser.add_argument("baseline",nargs="?",type=Path)
    args=parser.parse_args()
    compare(args.file,args.baseline)
