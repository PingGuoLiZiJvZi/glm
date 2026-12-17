"""Join the two independent runs by case, step and the four boundary digests."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from .stage_record import _metadata


def record(root, folder, front):
    report = json.loads(front.read_bytes())
    manifest = json.loads((folder / "manifest.json").read_bytes())
    version = sha256((folder / "libglm_mega.so").read_bytes()).hexdigest()
    if (manifest["library"] != version or report["failure"] or not report["handoff_check"]):
        raise ValueError("incomplete or mismatched handoff")
    checked = {}
    for row in report["reports"]:
        if not (row["scope"] == "pp0" and row["version"] == version
                and row["correct"] and row["graph_ok"]):
            raise ValueError(f"failed sender batch {row['batch_id']}")
        case, name = Path(row["reference"]).parts[-2:]
        key = case, name
        if key in checked:
            raise ValueError(f"duplicate sender step {key}")
        checked[key] = row["batch_id"]

    results = []
    for ref, item in manifest["inputs"].items():
        case, name = Path(ref).parts[-2:]
        ordered = name.replace("back-", "ordered-")
        batch_id = checked.pop((case, ordered))
        path = root / case
        source = _metadata(path / ordered)
        shards = [source["tensors"][f"shard.{rank}"] for rank in range(4)]
        follow = item.get("follow")
        if follow:
            # The original sender used the CPU tokens. The receiver used
            # independently replayed rows for the changed token owners.
            file = follow["file"]
            replay = _metadata(path / file)
            if (replay["original"] != shards or replay["front"] != item["front"]
                    or replay["changed"] != follow["changed"]
                    or replay["source_step"] != follow["source_step"]):
                raise ValueError(f"unbound feedback continuation {ref}")
            shards = [replay["tensors"][f"shard.{rank}"] for rank in range(4)]
        if shards != item["shards"]:
            raise ValueError(f"receiver boundary mismatch {ref}")
        results.append((batch_id, case, source["batch"]["batch_id"], name,
                        follow["file"] if follow else ordered,
                        len(follow["changed"]) if follow else 0, *(s[2] for s in shards)))
    if checked:
        raise ValueError(f"missing receiver steps {checked.keys()}")
    with (folder / "handoff.csv").open("x", newline="") as out:
        w = csv.writer(out)
        w.writerow(["sender_batch", "case", "step", "receiver", "source", "changed_rows",
                    "rank0", "rank1", "rank2", "rank3"])
        w.writerows(sorted(results))
    print("bound", len(results), "continuations", sum(bool(r[5]) for r in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("front", type=Path)
    record(**vars(parser.parse_args()))
