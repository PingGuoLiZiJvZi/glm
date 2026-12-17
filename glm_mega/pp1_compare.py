"""Compare two complete archived PP1 runs, preserving their raw decisions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from .back_record import reference_digest
from .stage_record import compare_runs


def load(folder, root):
    manifest=json.loads((folder/"manifest.json").read_text())
    if not manifest["eligible_for_ranking"] or manifest["failed"]:
        raise ValueError(f"{folder.name} has unresolved correctness failures")
    name=folder.name.removeprefix("baseline-")
    payload=(folder/f"pp1-{name}.json").read_bytes()
    run=json.loads(payload)
    if (not run.get("complete") or run["stop"]!=45 or run.get("failure")
            or sha256(payload).hexdigest()!=manifest["report"]
            or sha256((folder/"libglm_mega.so").read_bytes()).hexdigest()!=manifest["library"]
            or run["version"]!=manifest["library"]):
        raise ValueError("incomplete or changed PP1 archive")
    sources={}
    for ref,source in manifest["inputs"].items():
        case,file=Path(ref).parts[-2:]
        # Use the archived reference, even if a later experiment replaced the
        # working copy. Its header binds every tensor digest and parent.
        header=reference_digest(root/case/("pp1-"+name)/file)
        if header!=source.get("reference_digest",header):
            raise ValueError(f"changed reference for {case}/{file}")
        sources[ref]=dict(source,reference_digest=header)
    return run["reports"],sources


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--root",type=Path,default=Path("/data1/apo/glm/runs/retained82"))
    a=p.parse_args()
    print(json.dumps(compare_runs(load(a.baseline,a.root),load(a.candidate,a.root),
                                  scope="pp1"),indent=2))
