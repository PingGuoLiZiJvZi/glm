"""Preserve a complete PP0 run and compare only matching measured batches."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from .budget import PREFILL


def curve_source(rows):
    """A continued G4 validation must refer to one set of M measurements."""
    sources = [r["g4"].get("source_report") for r in rows if "g4" in r]
    if not any(sources):
        return None
    src = sources[0]
    if (not src or any(v!=src for v in sources)
            or not re.fullmatch(r"pp0-[a-zA-Z0-9_-]+\.json",src["report"])):
        raise ValueError("invalid G4 curve provenance")
    return src


def run_name(version, label=None):
    """Keep separate replay campaigns on one library without replacing evidence."""
    if not re.fullmatch("[0-9a-f]{64}", version):
        raise ValueError("expected a SHA256 library digest")
    if label is None:
        return version[:8]
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,63}", label):
        raise ValueError("invalid PP0 run label")
    return f"{version[:8]}-{label}"


def _metadata(path):
    # Payload hashes were checked during replay. Only the recorded identities
    # and execution contract are needed here, without paging in all KV.
    with path.open("rb") as stream:
        size, = struct.unpack("<Q",stream.read(8))
        if not 0 < size <= 100_000_000:
            raise ValueError(f"invalid header in {path}")
        return json.loads(json.loads(stream.read(size))["__metadata__"]["record"])


def _pin(path, dst):
    if dst.exists():
        if not path.samefile(dst):
            raise FileExistsError(f"previous archive must not be replaced: {dst}")
    else:
        dst.hardlink_to(path)


def archive(root, build, name):
    path = root/f"pp0-{name}.json"
    content = path.read_bytes()
    record = json.loads(content)
    if record.get("failure") is not None:
        raise ValueError(f"{name} incomplete: {record['failure']}")
    rows = record["reports"]
    version = rows[0]["version"]
    frozen = build/f"baseline-{name}"
    label = name.split("-",1)[1] if "-" in name else None
    if name!=run_name(version,label) or not all((frozen/f).is_file() for f in
            ("device/entry.cpp", "glm_mega/stage.py", "glm_mega/resident.py")):
        raise ValueError(f"{name} missing source snapshot")
    library, = [f for f in build.glob(f"libglm_*_{version[:8]}.so")
                if sha256(f.read_bytes()).hexdigest()==version]
    log = build/f"stage-{name}.log"
    if not log.read_text().rstrip().endswith(f"controlled exit {len(rows)}"):
        raise ValueError(f"{name} not drained")
    check_run(rows)
    result = {"library":version,"report":sha256(content).hexdigest(),"cases":{}}
    for ref in dict.fromkeys(r["reference"] for r in rows):
        case, ordered = Path(ref).parts[-2:]
        previous = root/case/name
        previous.mkdir(exist_ok=True)
        pp0 = ordered.replace("ordered-", "pp0-")
        source = ordered.removeprefix("ordered-")
        files = []
        for filename in (ordered, pp0, source):
            saved = previous/filename
            files.append(saved if saved.exists() else previous.parent/filename)
        m, out, cpu = map(_metadata, files)
        if (out["library_sha256"]!=version or out["reference"]!=ordered
                or m["source"]!=out["config"] or out["config"]!=cpu["config"]
                or m["batch"]!=cpu["batch"] or out["budget"]!=m["budget"]
                or not m["tensors"]["input"]==out["tensors"]["input"]==cpu["tensors"]["input"]):
            raise ValueError(f"{ref} has inconsistent references")
        for f in files:
            _pin(f,previous/f.name)
        preset=(m.get("prefix") or {}).get("preset")
        if preset:
            if json.loads((previous.parent/"preset.json").read_text())!=preset:
                raise ValueError("changed preset descriptor")
            for j,f in enumerate(preset["files"]):
                if f!=f"seed-{j}.safetensors":
                    raise ValueError("invalid seed name")
                _pin(previous.parent/f,previous/f)
            _pin(previous.parent/"preset.json",previous/"preset.json")
        result["cases"][ref] = {"input":m["tensors"]["input"],"source":m["source"],
                                "prefix":m.get("prefix") if case=="natural-0" else m["prefix"],"backend":m["backend"],"threads":m["threads"]}
    source=curve_source(rows)
    if source:
        path_in=root/source["report"]
        if sha256(path_in.read_bytes()).hexdigest()!=source["sha256"]:
            raise ValueError("changed G4 curve report")
        _pin(path_in,root/f"curve-{name}.json")
        for n in (32,*PREFILL):
            directory=root/("D32" if n==32 else f"M{n}")
            (directory/name).mkdir(exist_ok=True)
            for f in ("32.safetensors","ordered-32.safetensors"):
                if not (directory/name/f).exists():
                    _pin(directory/f,directory/name/f)
    # Copy small artifacts so an unrelated in-place build cannot mutate them.
    for dst, data in ((frozen/"libglm_mega.so",library.read_bytes()),(frozen/path.name,content),
                      (frozen/log.name,log.read_bytes()),
                      (frozen/"manifest.json",json.dumps(result,indent=2).encode())):
        if dst.exists():
            if data != dst.read_bytes():
                raise ValueError(f"archive conflict at {dst}")
        else:
            with dst.open("xb") as out:
                out.write(data)
    return rows,result["cases"]


def check_run(rows,scope="pp0"):
    if not rows or scope not in ("pp0","pp1"):
        raise ValueError("no measured batches")
    version = rows[0]["version"]
    for i,r in enumerate(rows):
        if (r["version"]!=version or r["scope"]!=scope or r["batch_id"]!=i
                or not r["correct"] or not r["graph_ok"] or r["first_difference"] is not None
                or scope=="pp1" and not (r.get("matches_canonical_feedback")
                                          and r.get("matches_ordered_reference"))
                or r["limit_ms"]!=r["plan"][scope]["ms"]/0.8
                or not (0 < r["ms"] < float("inf") and 0 < r["limit_ms"] < float("inf"))
                or r["timing_ok"]!=(r["ms"]<=r["limit_ms"])):
            raise ValueError(f"ineligible version or invalid batch {i}")


def cohort(rows, sources,scope="pp0"):
    check_run(rows,scope)
    counts = Counter()
    samples = {}
    for i,r in enumerate(rows):
        # A new graph or a switch has a different cache history from a warm
        # repeat. Include the previous graph for switch comparisons.
        prev = rows[i-1]["graph"] if i and r["graph_switch"] else None
        fields = ("cards","timebase","scenario","phase","first_graph","graph_switch","graph",
                  "d","p","y","req","requests","row_map","sample_rows","reference")
        key = json.dumps(([r[k] for k in fields],prev,sources[r["reference"]],
                          r["plan"] if scope=="pp1" else None), sort_keys=True)
        samples[key,counts[key]] = r
        counts[key] += 1
    return samples


def compare_runs(old, new, *, scope="pp0"):
    old, new = cohort(*old,scope=scope), cohort(*new,scope=scope)
    keys = old.keys() & new.keys()
    if not keys:
        raise ValueError("no matched batches")
    def score(group):
        matched = [r for k,r in group.items() if k in keys]
        return dict(version=matched[0]["version"], passed=sum(r["timing_ok"] for r in matched),
                    worst=max(r["ms"]/r["limit_ms"] for r in matched),
                    unmatched_ids=[r["batch_id"] for k,r in group.items() if k not in keys])
    ranks = [score(old),score(new)]
    winner = min(ranks,key=lambda s:(-s["passed"],s["worst"]))
    comparison=dict(matched=len(keys),versions=ranks,winner=winner["version"])
    if scope=="pp1":
        comparison["batches"]=[
            dict(batch_id=r["batch_id"],baseline_batch=old[k]["batch_id"],
                 baseline_ms=old[k]["ms"],ms=r["ms"],delta_ms=r["ms"]-old[k]["ms"])
            for k,r in new.items() if k in keys]
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--against")
    parser.add_argument("--root",type=Path,default=Path("/data1/apo/glm/runs"))
    parser.add_argument("--build",type=Path,default=Path("build"))
    args = parser.parse_args()
    current = archive(args.root,args.build,args.version)
    if args.against:
        prior = archive(args.root,args.build,args.against)
        print(json.dumps(compare_runs(prior,current),indent=2))
    else:
        print(args.version,"saved",len(current[0]),"batches")
