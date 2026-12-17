"""Prepare a separate four-card PP0 replay of a frozen, drained campaign.

Only prepare files. Leave active kernels, the current library and all
production paths untouched. Use the archived references even if a later
campaign has replaced the same case's ordered snapshot.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shlex

from .budget import PREFILL
from .stage_record import _metadata, check_run, run_name, curve_source


def case_order(archive):
    """Prefer the expanded list when a launcher supplies a shell array."""
    record=archive/"cases.txt"
    if record.exists():
        cases=record.read_text().splitlines()
    else:
        command=next(line for line in (archive/"run.sh").read_text().splitlines() if "--cases " in line)
        cases=[]
        for case in shlex.split(command.split("--cases ",1)[1]):
            if case.startswith(("-", ";", ">")):
                break
            cases.append(case)
    if not cases or not all(re.fullmatch("[a-zA-Z0-9-]+",case) for case in cases):
        raise ValueError("unexpected case list")
    return cases


def prepare(root, build, name, label):
    if not re.fullmatch("[a-f0-9]{8}(-[a-zA-Z0-9][a-zA-Z0-9_-]{0,63})?",name):
        raise ValueError("invalid campaign name")
    archive=build/f"baseline-{name}"
    manifest=json.loads((archive/"manifest.json").read_text())
    library=archive/"libglm_mega.so"
    version=sha256(library.read_bytes()).hexdigest()
    report=(archive/f"pp0-{name}.json").read_bytes()
    if (version!=manifest["library"] or version[:8]!=name[:8]
            or sha256(report).hexdigest()!=manifest["report"]):
        raise ValueError("changed library or batch record")
    record=json.loads(report)
    rows=record["reports"]
    check_run(rows)
    if record.get("failure") or rows[0]["version"]!=version or not (
            archive/f"stage-{name}.log").read_text().rstrip().endswith(f"controlled exit {len(rows)}"):
        raise ValueError("incomplete PP0 archive")
    folder="replay-"+run_name(version,label)
    work=build/folder
    data=root/folder
    if work.exists() or data.exists():
        raise FileExistsError(f"{folder} already exists, use a fresh label")
    # Recover the original ordering including duplicate cases. Never
    # execute archived shell code or point legacy output at the old root.
    cases=case_order(archive)
    directories=set(cases)
    if "G6" in cases:
        directories.update(("G6-11","G6-14"))
    if "G5" in cases:
        directories.add("L1")
    files={Path("inputs.json"):root/"inputs.json"}
    extra=""
    source=curve_source(rows)
    if source:
        curve=root/f"curve-{name}.json"
        if "G4" not in cases or sha256(curve.read_bytes()).hexdigest()!=source["sha256"]:
            raise ValueError("missing G4 measurements or changed report")
        files[Path(source["report"])]=curve
        extra=f" --g4-report /runs/{folder}/{source['report']}"
        for n in (32,*PREFILL):
            case="D32" if n==32 else f"M{n}"
            directories.add(case)
            for f in ("32.safetensors","ordered-32.safetensors"):
                files[Path(case)/f]=root/case/name/f
    if set(manifest["cases"])!={row["reference"] for row in rows}:
        raise ValueError("reference manifest differs from the campaign")
    for ref,m in manifest["cases"].items():
        case,ordered=Path(ref).parts[-2:]
        if case not in directories or not re.fullmatch(r"ordered-[0-9]+\.safetensors",ordered):
            raise ValueError(f"unsupported replay case {case}")
        original=ordered.removeprefix("ordered-")
        saved=root/case/name
        meta=_metadata(saved/ordered)
        if (meta["source"]!=m["source"] or meta["tensors"]["input"]!=m["input"]
                or meta.get("prefix")!=m["prefix"]):
            raise ValueError(f"ordered input changed for {ref}")
        for file in (original,ordered):
            files[Path(case)/file]=saved/file
        for prefix in m["prefix"] or {}:
            if prefix=="preset":
                preset=m["prefix"][prefix]
                if json.loads((saved/"preset.json").read_text())!=preset:
                    raise ValueError("changed preset descriptor")
                files[Path(case)/"preset.json"]=saved/"preset.json"
                for j,file in enumerate(preset["files"]):
                    if file!=f"seed-{j}.safetensors":
                        raise ValueError("invalid preset file")
                    files[Path(case)/file]=saved/file
                continue
            if not prefix.isdecimal():
                raise ValueError(f"invalid prefix in {ref}")
            key=Path(case)/f"{prefix}.safetensors"
            files.setdefault(key,root/key)
    if any(not f.is_file() for f in files.values()):
        raise FileNotFoundError("missing replay source")
    work.mkdir()
    data.mkdir()
    for key,f in files.items():
        (data/key).parent.mkdir(exist_ok=True)
        (data/key).hardlink_to(f)
    (work/"build").mkdir()
    (work/"build/libglm_mega.so").symlink_to(f"../../{archive.name}/libglm_mega.so")
    (work/"glm_mega").symlink_to(f"../{archive.name}/glm_mega")
    (work/"GLM-5.3-Flash-w8a8").symlink_to("../../GLM-5.3-Flash-w8a8")
    print(f"Prepared {len(files)} inputs for {version} without starting a device")
    print("GLM_RUNS="+shlex.quote(str(root.resolve()))+" OMP_NUM_THREADS=3 ./dev.sh --four bash -c "
          +shlex.quote(f"cd /work/build/{folder} && exec python3 -u -m glm_mega.stage "
                       f"--root /runs/{folder}{extra} --cases "+' '.join(cases)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("label")
    parser.add_argument("--root",type=Path,default=Path("/data1/apo/glm/runs"))
    args=parser.parse_args()
    prepare(args.root,Path("build"),args.version,args.label)
