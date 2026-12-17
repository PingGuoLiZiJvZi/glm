"""Freeze G3 admissions and real feedback using the normal CPU oracle.

OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.g3_inputs --sdot
OMP_NUM_THREADS=8 ./dev.sh python3 -m glm_mega.front_reference /runs/G3 0 1 2 3 4

Step 2 continues step 0, while step 1 is still in flight. Generate ordered
snapshots in one process so the continuation uses the ordered step 0 state.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import oracle
from .inputs import load
from .int_mm import DotProduct
from .protocol import Batch, Feedback, Request
from .reference import EOS, state_key
from .snapshot import compare, read
from .weights import Weights


STEPS = (0,1,2,3,4)
CAPACITY = 258
FRESH = (slice(0,64), slice(64,128), slice(128,130), slice(130,194), slice(194,258))


@dataclass(frozen=True)
class Offer:
    rid: int
    tokens: tuple
    limit: int


def offers(prompts):
    """Cycle the frozen alternating corpus, assigning a new ID on every offer."""
    if not prompts or len(prompts)%2:
        raise ValueError("expected the paired benchmark corpus")
    # The template has a common ten-token header. Retain content tokens
    # and vary lengths so a slot or row mixup can change the result.
    return tuple(Offer(300000+i, prompts[i%len(prompts)].tokens(129 if i==129 else 12+i%4),
                       2 if 2 <= i < 64 else 1) for i in range(CAPACITY))


def plan(queue, step, first=None):
    """Return the expected unpadded batch. Only step 2 consumes prior samples."""
    if step not in STEPS or len(queue) != CAPACITY:
        raise ValueError("invalid G3 step or offer count")
    requests, tokens = [], []
    if step == 2:
        if first is None:
            raise ValueError("missing G3 step 0 feedback")
        first.validate(plan(queue,0)[0])
        for item, c in zip(queue[FRESH[0]], first.commits, strict=True):
            if item.limit > 1 and not c.finished:
                requests.append(Request(item.rid,1,c.position,1,True,False))
                tokens.append(c.token)
    for item in queue[FRESH[step]]:
        requests.append(Request(item.rid,1,0,len(item.tokens),False,True))
        tokens.extend(item.tokens)
    return Batch(step, requests), torch.tensor(tokens,dtype=torch.int32)


def checked_feedback(batch, data, meta):
    fb = Feedback.unpack(batch, bytes(data["control"]), bytes(data["samples"]))
    if any(c.finished != (c.token in EOS) for c in fb.commits):
        raise ValueError(f"G3 {batch.batch_id} incorrect EOS")
    if meta["feedback"] != dict(batch_id=batch.batch_id, commits=[asdict(c) for c in fb.commits]):
        raise ValueError(f"G3 {batch.batch_id} feedback metadata mismatch")
    return fb


def _step(path, weights, batch, ids, state, config, backend):
    def check(data, fb):
        compare(batch.batch_id,0,"G3 input",ids,data["input"])
        tokens = data["logits"].argmax(1).tolist()
        done = [r.request_id for r,t in zip(batch.requests,tokens,strict=True) if t in EOS]
        expected = Feedback.from_samples(batch,tokens,done)
        if fb != expected or Feedback.unpack(batch,bytes(data["control"]),bytes(data["samples"])) != fb:
            raise ValueError(f"{path} feedback differs from greedy logits")
        for req in batch.requests:
            for layer in range(45):
                if data["state."+state_key(req,layer)+"position"].item() != req.end:
                    raise ValueError(f"{path} invalid committed position")
        return fb, oracle.subdict(data,"state.") if batch.batch_id == 0 else {}

    if path.exists():
        actual, data, meta = read(path)
        if actual != batch or meta["config"] != config:
            raise ValueError(f"{path} batch or configuration mismatch")
        return check(data,checked_feedback(batch,data,meta))
    print("generating",path,"N",batch.n,"Y",batch.y,flush=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        dest = Path(tmp)/path.name
        before = backend.calls if backend else 0
        feedback, data, _ = oracle.step(weights,batch,ids,state,dest,config)
        if backend and backend.calls == before:
            raise RuntimeError("G3 did not use SDOT")
        result = check(data, feedback)
        path.hardlink_to(dest)
        return result


def generate(root, steps=STEPS, *, backend=None):
    if not steps or len(set(steps)) != len(steps) or not set(steps).issubset(STEPS):
        raise ValueError("expected distinct G3 steps 0 through 4")
    torch.manual_seed(5300)
    inputs = root/"inputs.json"
    directory = root/"G3"
    directory.mkdir(exist_ok=True)
    queue = offers(load(inputs)[0])
    weights = Weights()
    config = oracle.version(weights,inputs)
    if backend:
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    first, saved = None, {}
    for i in STEPS:
        if i not in steps and not (i == 0 and 2 in steps):
            continue
        path = directory/f"{i}.safetensors"
        if i not in steps and not path.exists():
            raise FileNotFoundError("generate step 0 first or include it in --steps")
        batch, ids = plan(queue,i,first)
        state = {}
        if i == 2:
            for req in batch.requests:
                if req.history:
                    prefix = f"{req.request_id}.{req.generation}."
                    state.update((k,v) for k,v in saved.items() if k.startswith(prefix))
            saved.clear()
        fb, previous = _step(path,weights,batch,ids,state,config,backend)
        if i == 0:
            first = fb
            if 2 in steps:
                saved = previous
        eos = [c.request_id for c in fb.commits if c.finished]
        print("G3",i,"N",batch.n,"Y",batch.y,"EOS",eos or "none",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("/runs"))
    parser.add_argument("--steps",nargs="+",type=int,choices=STEPS,default=STEPS)
    parser.add_argument("--sdot",action="store_true")
    args = parser.parse_args()
    with (DotProduct() if args.sdot else nullcontext()) as backend:
        generate(args.root,args.steps,backend=backend)


if __name__ == "__main__":
    main()
