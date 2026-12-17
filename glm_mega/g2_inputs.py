"""Generate or resume the 63-decode plus 16385-token G2 CPU sequence.

OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.g2_inputs --sdot --through 63
OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.g2_inputs --sdot

The first 63 singleton prefixes are shared with G1-D63. Its decode outputs
are never used. Every later input comes from the mixed-batch oracle and
the original prompt stream. Each cut has a normal oracle.step snapshot.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import g1_inputs, oracle
from .inputs import load
from .int_mm import DotProduct
from .long_prefix import _fields
from .protocol import Batch, Feedback, Request
from .reference import EOS, state_key
from .shared_prefix import _link
from .snapshot import compare, read
from .weights import Weights


STEPS = (63, 64, 65)
PROMPT = (63, 1)
LENGTH = 16385


def max_tokens():
    """Request 0 stops after one delivery. Other decode owners may also hit EOS."""
    return {(i, 1): 1 if i in (0, 63) else 2 for i in range(64)}


def prefill_tokens(root, name):
    if name != "G2":
        raise ValueError("expected G2")
    prompts, _ = load(Path(root)/"inputs.json")
    return {PROMPT: prompts[63].tokens(LENGTH)}


def replay_prompt(path, records):
    """Bind all three saved boundaries to the one offered prompt stream."""
    streams = prefill_tokens(path.parent, path.name)
    prompt = torch.as_tensor(streams[PROMPT], dtype=torch.int32)
    cursor = 0
    for step, (batch, ids, *_) in zip(STEPS, records, strict=True):
        n = len(batch.requests) - 1
        stop = min(LENGTH, cursor + 8192 - n)
        expected = Request(*PROMPT, cursor, stop-cursor, False, stop == LENGTH, cursor)
        if (batch.batch_id != step or batch.requests[-1] != expected
                or any(not r.decode for r in batch.requests[:-1])
                or batch.row_map != tuple(range(batch.n))):
            raise ValueError(f"G2 {step} prompt placement differs from the remaining queue")
        compare(step, 23, "G2 prompt", prompt[cursor:stop], ids[n:])
        cursor = stop
    if cursor != LENGTH:
        raise ValueError("G2 prompt stream ended before the last row")
    return streams


def _check(batch, data, ids):
    compare(batch.batch_id, 0, "input", ids, data["input"])
    feedback = Feedback.unpack(batch, bytes(data["control"]), bytes(data["samples"]))
    tokens = data["logits"].argmax(1).tolist()
    sampled = (r for r in batch.requests if r.sample)
    done = [r.request_id for r, token in zip(sampled, tokens, strict=True) if token in EOS]
    if feedback != Feedback.from_samples(batch, tokens, done):
        raise ValueError(f"G2 {batch.batch_id} feedback differs from greedy sampling")
    state = oracle.subdict(data, "state.")
    fields = 0
    for r in batch.requests:
        for layer in range(45):
            base = state_key(r, layer)
            pos = state[base+"position"]
            if pos.dtype != torch.int32 or pos.shape != (1,) or pos.item() != r.end:
                raise ValueError(f"G2 {batch.batch_id} bad position for {base}")
            fields += 1
            for key, (shape, dtype) in _fields(layer, r.end).items():
                x = state[base+key]
                if x.shape != shape or x.dtype != dtype:
                    raise ValueError(f"G2 {batch.batch_id} wrong state for {base}{key}")
                fields += 1
    if fields != len(state):
        raise ValueError("G2 unexpected state owner or field")
    return feedback, state


def _step(path, batch, ids, state, weights, config, backend):
    if path.exists():
        previous, data, meta = read(path)
        if previous != batch or meta["config"] != config:
            raise ValueError(f"{path} batch or configuration mismatch")
        fb, saved = _check(batch, data, ids)
        if meta["feedback"] != dict(batch_id=batch.batch_id, commits=[asdict(c) for c in fb.commits]):
            raise ValueError(f"{path} feedback metadata mismatch")
        return fb, saved
    print(f"generating {path} N={batch.n} Y={batch.y} prompt offset={batch.requests[-1].offset}",
          flush=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp)/path.name
        before = backend.calls if backend else 0
        reported, data, _ = oracle.step(weights, batch, ids, state, pending, config)
        if backend and backend.calls == before:
            raise RuntimeError("the requested SDOT backend was not used")
        fb, saved = _check(batch, data, ids)
        if reported != fb:
            raise ValueError(f"{path} inconsistent feedback")
        path.hardlink_to(pending)
        return fb, saved


def _initial(root, directory, prompts, frozen, config, resume):
    # A resumed step consumes the mixed predecessor's committed state.
    # Check the shared hard links without hashing the old 45 GiB again.
    for i in range(STEPS[0]):
        source = g1_inputs.prefix_path(root, i)
        dest = directory/f"{i}.safetensors"
        if (resume or dest.exists()) and not dest.samefile(source):
            raise FileExistsError(f"conflicting G2 prefix {dest}")
    state = {}
    if not resume:
        for i, (source, values) in enumerate(g1_inputs.prefixes(root, prompts, frozen, STEPS[0], config)):
            _link(source, directory/f"{i}.safetensors")
            state.update(values)
    return state


def generate(root, *, through=STEPS[-1], backend=None):
    if through not in STEPS:
        raise ValueError("expected G2 step 63, 64 or 65")
    torch.manual_seed(5300)
    inputs = root/"inputs.json"
    prompts, frozen = load(inputs)
    initial, ids = g1_inputs.plan(prompts, frozen, "G1-D63")
    decoded, tokens = initial.requests, ids.tolist()
    stream = prompts[63].tokens(LENGTH)
    directory = root/"G2"
    directory.mkdir(exist_ok=True)
    files = {i:directory/f"{i}.safetensors" for i in STEPS}
    existing = [i for i, path in files.items() if path.exists()]
    if tuple(existing) != STEPS[:len(existing)]:
        raise ValueError("G2 missing an earlier checkpoint")
    weights = Weights()
    config = oracle.version(weights, inputs)
    if backend:
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    state = _initial(root, directory, prompts, frozen, config, bool(existing))
    limits, delivered = max_tokens(), Counter()
    cursor = 0
    for step, path in files.items():
        stop = min(LENGTH, cursor+8192-len(decoded))
        prompt = Request(*PROMPT, cursor, stop-cursor, False, stop == LENGTH, cursor)
        batch = Batch(step, (*decoded, prompt))
        ids = torch.tensor([*tokens, *stream[cursor:stop]], dtype=torch.int32)
        feedback, state = _step(path, batch, ids, state, weights, config, backend)
        # Keep the original feedback bytes. The device enforces generation
        # limits separately, after accepting the sampled token.
        decoded, tokens = [], []
        for c in feedback.commits:
            key = c.request_id, c.generation
            if c.token is not None:
                delivered[key] += 1
                if not c.finished and delivered[key] < limits[key]:
                    decoded.append(Request(*key, c.position, 1, True, False))
                    tokens.append(c.token)
        cursor = stop
        print(f"G2 {step} prompt end={stop} decode next={len(decoded)} Y={batch.y}", flush=True)
        if step == through:
            break
        keep = tuple(f"{k}.{g}." for k, g in [PROMPT, *((r.request_id, r.generation) for r in decoded)])
        state = {k:v for k, v in state.items() if k.startswith(keep)}
    if through == STEPS[-1] and (decoded or cursor != LENGTH or delivered[PROMPT] != 1):
        raise ValueError("incomplete G2 sequence")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--through", type=int, choices=STEPS, default=STEPS[-1])
    parser.add_argument("--sdot", action="store_true")
    args = parser.parse_args()
    with (DotProduct() if args.sdot else nullcontext()) as backend:
        generate(args.root, through=args.through, backend=backend)


if __name__ == "__main__":
    main()
