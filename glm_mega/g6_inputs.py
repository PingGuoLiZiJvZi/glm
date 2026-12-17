"""Independent G6 CPU and arithmetic-order references for 14 and 11 pages.

OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.g6_inputs --sdot
OMP_NUM_THREADS=8 ./dev.sh python3 -m glm_mega.g6_inputs --ordered

Both paths start with the same 1408-row batch and its real first samples.
Only the pressured path replays the committed A and B prompts. Rebuilds
do not sample, so A and B resume from the original step 0 feedback.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import oracle
from .inputs import load
from .int_mm import DotProduct
from .protocol import Batch, Feedback, Request
from .reference import EOS, state_key
from .shared_prefix import _link
from .snapshot import compare, read
from .weights import Weights


STEPS = {14:(0,1), 11:(0,1,2,3)}
LENGTHS = (128,256,1024)
IDS = (600000,600001,600002)


def streams(root):
    prompts, _ = load(root/"inputs.json")
    return tuple(prompts[i].tokens(n) for i,n in enumerate(LENGTHS))


def plan(logs, pages, step, first=None):
    if step not in STEPS[pages] or tuple(map(len,logs)) != LENGTHS:
        raise ValueError("invalid G6 step or prompt lengths")
    rebuild = (pages,step) == (11,2)
    if not step or rebuild:
        owners = range(2 if rebuild else 3)
        requests = [Request(IDS[i],1,0,LENGTHS[i],False,not rebuild) for i in owners]
        tokens = [t for i in owners for t in logs[i]]
    else:
        first.validate(plan(logs,pages,0)[0])
        if any(c.finished for c in first.commits):
            raise ValueError("G6 real EOS before the three-page shortfall")
        owners = range(3) if pages==14 else (2,) if step==1 else (0,1)
        requests = [Request(IDS[i],1,LENGTHS[i],1,True,False) for i in owners]
        tokens = [first.commits[i].token for i in owners]
    return Batch(step,requests), torch.tensor(tokens,dtype=torch.int32)


def feedback(batch, data, meta=None):
    fb = Feedback.unpack(batch,bytes(data["control"]),bytes(data["samples"]))
    if any(c.finished != (c.token in EOS) for c in fb.commits):
        raise ValueError(f"G6 incorrect EOS at step {batch.batch_id}")
    if meta is not None and meta["feedback"] != dict(batch_id=batch.batch_id,
                                                     commits=[asdict(c) for c in fb.commits]):
        raise ValueError("G6 feedback metadata differs")
    if "logits" in data:
        ids = data["logits"].argmax(1).tolist()
        if ids != [c.token for c in fb.commits if c.token is not None]:
            raise ValueError("G6 feedback differs from greedy logits")
    return fb


def _cpu(path, weights, batch, ids, config, state, backend):
    def checked(data, meta=None):
        compare(batch.batch_id,0,"G6 input",ids,data["input"])
        for r in batch.requests:
            for layer in range(45):
                if data["state."+state_key(r,layer)+"position"].item() != r.end:
                    raise ValueError(f"G6 incorrect committed position at {path}")
        return feedback(batch,data,meta), oracle.subdict(data,"state.")

    if path.exists():
        old, data, meta = read(path)
        if old != batch or meta["config"] != config:
            raise ValueError(f"G6 batch or configuration mismatch at {path}")
        return checked(data,meta)
    with TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp)/path.name
        before = backend.calls if backend else 0
        fb, data, _ = oracle.step(weights,batch,ids,state,dest,config)
        if backend and backend.calls == before:
            raise RuntimeError("G6 did not use SDOT")
        result = checked(data)
        if fb != result[0]:
            raise ValueError(f"G6 feedback mismatch at {path}")
        path.hardlink_to(dest)
        return result


def generate(root, backend=None):
    torch.manual_seed(5300)
    logs = streams(root)
    w = Weights()
    config = oracle.version(w,root/"inputs.json")
    if backend:
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    base, pressure = root/"G6-14", root/"G6-11"
    for directory in (base,pressure):
        directory.mkdir(exist_ok=True)
    batch, ids = plan(logs,14,0)
    first, committed = _cpu(base/"0.safetensors",w,batch,ids,config,{},backend)
    _link(base/"0.safetensors",pressure/"0.safetensors")
    if any(c.finished for c in first.commits):
        raise ValueError(f"G6 cannot request three new pages after real EOS: {first}")

    # Never let a previous owner supply a stale tensor on a fresh rebuild.
    # The current C-only decode must not replace the A/B sampled token log.
    outcomes = {}
    for pages, steps in STEPS.items():
        prior = committed
        for step in steps[1:]:
            batch, ids = plan(logs,pages,step,first)
            owners = tuple(f"{r.request_id}.{r.generation}." for r in batch.requests if r.history)
            state = {k:v for k,v in prior.items() if k.startswith(owners)}
            path = root/f"G6-{pages}"/f"{step}.safetensors"
            fb, prior = _cpu(path,w,batch,ids,config,state,backend)
            for c in fb.commits:
                if c.token is not None:
                    if pages == 14:
                        outcomes[c.request_id] = c
                    elif outcomes.pop(c.request_id) != c:
                        raise ValueError(f"G6 resumed feedback differs for request {c.request_id}")
            print(path,"N",batch.n,"Y",batch.y,"rebuilt",batch.n if not batch.y else 0,flush=True)
    if outcomes:
        raise ValueError("missing G6 continuation")


def ordered(root):
    """Reuse the common first ordered batch. Resume only from ordered state."""
    import ctypes
    import torch_npu
    from .device import mapping
    from .front_reference import freeze

    torch.npu.set_device(0)
    if mapping(ctypes.CDLL("libascendcl.so")) != [8]:
        raise ValueError("front_reference records development card 8")
    w = Weights()
    base, pressure = root/"G6-14", root/"G6-11"
    if not (base/"0.safetensors").samefile(pressure/"0.safetensors"):
        raise ValueError("G6 initial CPU snapshot is not shared")
    for pages, steps in STEPS.items():
        directory = root/f"G6-{pages}"
        if pages == 11:
            _link(base/"ordered-0.safetensors",pressure/"ordered-0.safetensors")
        state = {}
        missing = False
        for i in steps:
            dst = directory/f"ordered-{i}.safetensors"
            if dst.exists():
                if missing:
                    raise ValueError(f"G6 ordered checkpoint gap before {dst}")
                continue
            missing = True
        for i in steps:
            if not (directory/f"ordered-{i}.safetensors").exists():
                freeze(w,directory,i,state,resume_ordered=bool(i and not state))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/runs"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sdot",action="store_true")
    mode.add_argument("--ordered",action="store_true")
    args = parser.parse_args()
    if args.ordered:
        ordered(args.root)
    else:
        with (DotProduct() if args.sdot else nullcontext()) as backend:
            generate(args.root,backend)
