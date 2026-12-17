"""Preserve PP1 evidence, including any failed rows excluded from ranking."""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import json
from pathlib import Path
import shutil

from .stage_record import _metadata, _pin
from .pp0_summary import batch_table, summarize
from .budget import DECODE, PREFILL


def reference_digest(file):
    return sha256(json.dumps(_metadata(file),sort_keys=True).encode()).hexdigest()


def resident_coverage(rows):
    """Check the actual queue sequence, bucket holes and prompt cuts in one run."""
    sweep=[r for r in rows if "g1" in r]
    coverage={}
    if sweep:
        queues=sweep[0]["g1"]["queues"]
        last=[0]*4
        for i,r in enumerate(sweep,sweep[0]["batch_id"]):
            event=r["g1"]
            if (r["batch_id"]!=i or event["queues"]!=queues or len(queues)!=4
                    or any(a>=b for a,b in zip(last,event["tickets"],strict=True))):
                raise ValueError("G1 queue or ticket discontinuity")
            last=event["tickets"]
        graphs=sorted({r["graph"] for r in sweep})
        holes={(r["d"],r["p"],r["y"]) for r in sweep if r["scenario"].startswith("G1-")}
        expected={(n,0,n) for n in (3,9,17,33,63)}
        expected.update((32,n-32,32+(n==129)) for n in (65,127,129,8191))
        if (graphs!=list(DECODE+PREFILL) or holes!=expected or
                [r["graph"] for r in (sweep[0],sweep[-2],sweep[-1])]!=[1,8192,1]):
            raise ValueError("missing G1 graph, interpolation or return")
        coverage["G1"]=dict(graphs=graphs,first=sweep[0]["batch_id"],last=sweep[-1]["batch_id"])
    chunks=[r for r in rows if "g2" in r]
    if chunks:
        cuts=[(r["d"],r["g2"]["start"],r["g2"]["stop"],r["g2"]["last"],
               r["g2"]["sampled"]) for r in chunks]
        if (cuts!=[(63,0,8129,False,False),(62,8129,16259,False,False),(0,16259,16385,True,True)]
                or [r["g2"]["delivered"] for r in chunks]!=[0,0,1]
                or [r["batch_id"] for r in chunks]!=list(range(chunks[0]["batch_id"],chunks[0]["batch_id"]+3))):
            raise ValueError("G2 discontinuity or misplaced first token")
        coverage["G2"]=dict(cuts=cuts)
    return coverage


def archive(root,work,label):
    src=work/"libglm_mega.so"
    version=sha256(src.read_bytes()).hexdigest()
    name=version[:8]+"-"+label
    path=root/f"pp1-{name}.json"
    run=json.loads(path.read_bytes())
    rows=run["reports"]
    log=work/f"{label}.log"
    if (run["stop"]!=45 or not run.get("complete",True) or version!=run["version"] or not rows or
            not log.read_text().rstrip().endswith(f"controlled exit {len(rows)}")):
        raise ValueError("incomplete PP1 run")
    folder=work.parent/f"baseline-{name}"
    if (folder/src.name).read_bytes()!=src.read_bytes():
        raise ValueError("archived PP1 library differs")
    refs={}
    failed=[]
    parents={}
    for i,r in enumerate(rows):
        if r["batch_id"]!=i or r["scope"]!="pp1" or r["version"]!=version:
            raise ValueError(f"inconsistent PP1 batch {i}")
        if not (r["correct"] and r["graph_ok"] and r["matches_canonical_feedback"]
                and r.get("matches_ordered_reference") and r["first_difference"] is None):
            failed.append(i)
        if r["reference"] in refs: continue
        case,file=Path(r["reference"]).parts[-2:]
        folder_in=root/case
        ref=folder_in/file
        meta=_metadata(ref)
        if meta["budget"]!=r["plan"] or meta["batch"]["graph"]!=r["graph"]:
            raise ValueError("reference budget or graph changed")
        pinned=folder_in/("pp1-"+name)
        pinned.mkdir(exist_ok=True)
        _pin(ref,pinned/file)
        refs[r["reference"]]=dict(front=meta["front"],shards=meta["shards"],
                                  reference_digest=sha256(json.dumps(meta,sort_keys=True).encode()).hexdigest(),
                                  control=meta["tensors"]["control"],samples=meta["tensors"]["samples"])
        if "follow" in meta:
            follow=meta["follow"]
            _pin(folder_in/follow["file"],pinned/follow["file"])
            refs[r["reference"]]["follow"]=follow
        if "preset_prefix" in meta:
            prefix=meta["preset_prefix"]
            files=["preset.json",*prefix["preset"]["files"]]
            if "127" in prefix:
                files.append("127.safetensors")
            for f in files:
                _pin(folder_in/f,pinned/f)
            refs[r["reference"]]["preset_prefix"]=prefix
        for field,origin,srcfile in (("decode_parent","D64","back-64.safetensors"),
                                     ("mixed_decode_source","M128","back-32.safetensors"),
                                     ("g1_65_source","G1-M65","back-32.safetensors"),
                                     ("g1_129_source","G1-M129","back-32.safetensors"),
                                     ("mixed_parent","M8192","back-32.safetensors")):
            if field not in meta: continue
            if field not in parents:
                original=root/origin/srcfile
                parents[field]=reference_digest(original)
                dest=original.parent/("pp1-"+name)
                dest.mkdir(exist_ok=True)
                _pin(original,dest/original.name)
            if parents[field]!=meta[field]:
                raise ValueError(f"{origin} reference changed after projection")
            refs[r["reference"]][field]=parents[field]
    for f in (path,log):
        if not (folder/f.name).exists(): shutil.copyfile(f,folder/f.name)
    with (folder/"batches.csv").open("w",newline="") as out:
        batch_table(run,out)
    with (folder/"table.md").open("w") as out,redirect_stdout(out):
        summarize(run)
    manifest=dict(library=version,report=sha256(path.read_bytes()).hexdigest(),inputs=refs,
                  failed=failed,eligible_for_ranking=not failed)
    coverage=resident_coverage(rows)
    if coverage:
        manifest["coverage"]=coverage
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(name,"timely",sum(r["timing_ok"] for r in rows),"of",len(rows),
          "fully passed",sum(r["status"]=="ok" for r in rows),"correctness failures",failed)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("label")
    parser.add_argument("--root",type=Path,default=Path("/data1/apo/glm/runs/retained82"))
    parser.add_argument("--work",type=Path,default=Path("build/back"))
    args=parser.parse_args()
    archive(args.root,args.work,args.label)
