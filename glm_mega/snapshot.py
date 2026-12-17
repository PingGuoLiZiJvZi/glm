"""Atomic, CPU-readable state snapshots and exact first-difference diagnostics."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .protocol import Batch, Request


def fingerprint(x):
    data = x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
    return sha256(memoryview(data)).hexdigest()


def describe(x):
    return [list(x.shape), str(x.dtype), fingerprint(x)]


def compare(batch_id, layer, name, expected, actual):
    where = f"batch={batch_id} layer={layer} tensor={name}"
    if expected.shape != actual.shape or expected.dtype != actual.dtype:
        raise ValueError(f"{where} expected {expected.shape}/{expected.dtype}, "
                         f"got {actual.shape}/{actual.dtype}")
    x, y = [t.detach().contiguous().cpu() for t in (expected, actual)]
    width = x.element_size()
    a, b = [t.reshape(-1).view(torch.uint8) for t in (x, y)]
    if not torch.equal(a, b):
        offset = int((a != b).byte().argmax()) // width
        idx = tuple(i.item() for i in torch.unravel_index(torch.tensor(offset), x.shape))
        raise ValueError(f"{where} index={idx} expected {x[idx].item()}, got {y[idx].item()}")
    finite(where, x)


def finite(name, x):
    if x.is_floating_point() and not torch.isfinite(x).all():
        raise ValueError(f"non-finite {name}")


class Recorder:
    """Keep small hashes for all events. Save selected tensors only for local replay."""
    def __init__(self, batch_id, layers=(), previous=None):
        self.batch_id = batch_id
        self.layers = set(layers)
        self.events = {}
        self.values = {}
        self.previous = previous

    def __call__(self, layer, field, x):
        key = f"{layer}.{field}"
        if key in self.events:
            raise ValueError(f"duplicate {key}")
        finite(key, x)
        self.events[key] = describe(x)
        if self.previous is not None:
            events, values = self.previous
            if events.get(key) != self.events[key]:
                if key in values:
                    compare(self.batch_id, layer, field, values[key], x)
                raise ValueError(f"batch={self.batch_id} layer={layer} tensor={field} hash differs")
        if layer in self.layers or field in ("gate.ids", "gate.probs") or field.endswith(".selected"):
            self.values[key] = x.detach().contiguous().cpu().clone()


def write(path, batch, tensors, **metadata):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    cpu = {k: v.detach().cpu().contiguous() for k, v in tensors.items()}
    for k, v in cpu.items():
        finite(k, v)
    info = dict(format=1, batch=asdict(batch), tensors={k: describe(v) for k,v in cpu.items()},
                **metadata)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temp = Path(f.name)
    try:
        save_file(cpu, str(temp), metadata={"record": json.dumps(info, allow_nan=False)})
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return info["tensors"]


def read(path, *, include=None, verified=None, readers=None, reference_kv=None):
    """Verify consumed tensors. Only immutable ordered references may share KV.

    A shared entry is an expected value, never evidence about another file's
    physical bytes. Callers requesting verified file digests always read it.
    """
    if verified is not None and reference_kv is not None:
        raise ValueError("verified file digests require direct reads")
    with safe_open(path, framework="pt", device="cpu") as f:
        info = json.loads(f.metadata()["record"])
        record = info.pop("batch")
        record["requests"] = tuple(Request(**v) for v in record["requests"])
        batch = Batch(**record)
        desc = info.pop("tensors")
        if info.pop("format") != 1 or set(desc) != set(f.keys()):
            raise ValueError("invalid snapshot manifest")
        tensors = {}
        pending = {}
        new_kv = {}
        for key in f.keys():
            if include is not None and not include(key):
                continue
            v = f.get_tensor(key)
            if reference_kv is not None and v.nbytes >= 65536:
                parts = key.split(".")
                if len(parts) == 4 and parts[2] in ("kv", "pools") and parts[0].isdigit():
                    shape, dtype, digest = desc[key]
                    if list(v.shape) != shape or str(v.dtype) != dtype:
                        raise ValueError(f"invalid reference layout {key}")
                    identity = tuple(shape), dtype, digest
                    # Identical rank copies can occur before the first hash
                    # finishes. Publish nothing until all the reads succeed.
                    shared = new_kv.get(identity, reference_kv.get(identity))
                    if shared is not None:
                        tensors[key] = shared
                        continue
                    new_kv[identity] = v
            if readers is not None and v.nbytes >= 1 << 20:
                pending[key] = readers.submit(describe, v)
            elif describe(v) != desc[key]:
                raise ValueError(f"corrupt tensor {key}")
            tensors[key] = v
        for key, job in pending.items():
            if job.result() != desc[key]:
                raise ValueError(f"corrupt tensor {key}")
        if verified is not None:
            verified.update((k,desc[k]) for k in tensors)
        for name,source in info.get("replicas",{}).items():
            if include is not None and not include(name):
                continue
            parts=name.split(".")
            if (name in desc or parts[0] not in ("1","2","3") or len(parts)!=4
                    or parts[2] not in ("kv","pools") or source!="0."+name[2:]
                    or info["events"][name]!=desc[source]):
                raise ValueError(f"invalid replica {name}")
            tensors[name]=tensors[source]
        if new_kv:
            reference_kv.update(new_kv)
    return batch, tensors, info
