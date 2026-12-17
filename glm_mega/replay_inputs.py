"""Validate immutable replay sources before starting the resident PP0 session."""
from pathlib import Path

from .prefix import restore
from .snapshot import compare, read


def _prefix_field(key):
    return key=="input" or (key.startswith("state.") and int(key.split(".")[3])<24)


def _ordered_field(key):
    # Read every output consumed by verify_front. Offline traces of
    # intermediate activations are used only in first-difference analysis.
    parts = key.split(".")
    return (key=="input" or key.startswith("shard.")
            or (len(parts)>=3 and parts[0] in ("0","1","2","3") and parts[1].isdigit())
            or parts[-1] in ("selected","ids","prob"))


def case_steps(root, case):
    if case == "natural-0":
        return (0, 1)
    if case.startswith("G1-"):
        from .g1_inputs import step_id
        return (step_id(case),)
    if case == "G3":
        from .g3_inputs import STEPS
        return STEPS
    if case == "G2":
        from .g2_inputs import STEPS
        return STEPS
    if case in ("L1", "L4", "G5"):
        from .inputs import load
        from .oracle import prefill_chunks
        prompts, frozen = load(root/"inputs.json")
        source = "L1" if case=="G5" else case
        step = sum(1 for _ in prefill_chunks(prompts, frozen[source])) - 1
        if case == "G5":
            return (step-1,)
    else:
        step = int(case[1:]) if case.startswith("D") else 32 if case.startswith("M") else 0
    return (step, step+1) if case in ("D1", "C8192") else (step,)


def identity(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


class ReplayInputs:
    """Only read-only CPU sources are shared, never the working device state."""
    def __init__(self, root, cases, *, compact=False, curve=None, readers=None):
        from .kda_order import sender_order
        self.records = {}
        self.seeds = {}
        self.files = {}
        self.cases = []
        self.g6 = None
        self.curve = curve
        self.curve_cases = set()
        if curve:
            from .g4_replay import plans
            if "G4" not in cases or compact:
                raise ValueError("a saved curve requires a full G4 replay")
            self.curve_cases = {"M"+str(p["expected"]) if p["queue_depth"] else "D32"
                                for p in plans(curve[0],8192)}
            cases = [*sorted(self.curve_cases),*cases]
        shared = {}
        reference_kv = {}

        def checked(path, part="prefix"):
            key = identity(path)
            if (key,part) not in shared:
                include = {"prefix":_prefix_field,"ordered":_ordered_field,
                           "feedback":("input","control","samples").__contains__}[part]
                value = read(path,include=include,readers=readers,
                             reference_kv=reference_kv if part=="ordered" else None)
                if key != identity(path):
                    raise ValueError(f"snapshot changed while reading {path}")
                shared[key,part] = value
            self.files[path] = key
            return shared[key,part]

        def history(path):
            from .long_prefix import _history
            key = identity(path)
            value = _history(path)
            if key != identity(path):
                raise ValueError(f"history changed while reading {path}")
            self.files[path] = key
            return value

        for index,case in enumerate(cases):
            directory = Path(root)/("L1" if case=="G5" else case)
            if case == "G4":
                from .g4_replay import CASES
                if not curve and (compact or any((directory.parent/name,(32,)) not in self.cases for name in CASES)):
                    raise ValueError("G4 requires D32 and all seven M cases first")
                self.cases.append((directory,()))
                continue
            if case == "G6":
                from .g6_replay import G6Replay
                if compact or self.g6 is not None:
                    raise ValueError("G6 requires one full replay")
                self.g6 = G6Replay(root)
                self.cases.append((directory, ()))
                continue
            steps = (0,) if compact and case == "natural-0" else case_steps(root, case)
            if index >= len(self.curve_cases):
                self.cases.append((directory, steps))
            for step in steps:
                if (directory, step) in self.records:
                    continue
                batch, source, meta = checked(directory/f"{step}.safetensors","feedback")
                ref = None
                if not compact:
                    ref = checked(directory/f"ordered-{step}.safetensors","ordered")
                    if ref[0] != batch or ref[2]["source"] != meta["config"]:
                        raise ValueError("ordered replay source differs from CPU snapshot")
                    # Older PP0 files predate explicit mHC and prefix tags.
                    # Their KDA mode was already recorded for blocked batches.
                    for key,expected in sender_order(batch).items():
                        default = {"kda_order":"serial","aligned_prompt":0}.get(key,expected)
                        if ref[2].get(key,default) != expected:
                            raise ValueError(f"{directory}/{step} requires {key}={expected}")
                    compare(step, 0, "ordered input", source["input"], ref[1]["input"])
                cpu = {name:source[name] for name in ("input", "control", "samples")}
                self.records[directory, step] = (batch, cpu, meta), ref
                if step == steps[0] and any(r.history for r in batch.requests):
                    seed = restore(directory, step, batch, meta["config"], reader=checked,
                                   history_reader=history if directory.name=="L1" else None)
                    if seed[2] != ref[2]["prefix"]:
                        raise ValueError("decode prefix differs from the frozen reference")
                    self.seeds[directory, step] = seed[:2]
        self.unique_files = len(set(self.files.values())) + (self.g6.unique_files if self.g6 else 0)

    def check_files(self, directory):
        for path, key in self.files.items():
            if path.parent == directory and identity(path) != key:
                raise ValueError(f"replay source replaced after validation {path}")
