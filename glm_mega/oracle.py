"""Build replay records from the frozen inputs, CPU only."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import torch

from .inputs import load, sequences
from .protocol import Batch, Boundary, Feedback, Request
from .reference import EOS, Trace, run, state_key
from .snapshot import Recorder, read, write, compare
from .weights import Weights


def subdict(data, prefix):
    return {k[len(prefix):]: v for k,v in data.items() if k.startswith(prefix)}


def prefill_chunks(prompts, rows):
    for r, tokens in zip(rows, sequences(prompts, rows)):
        history = 0
        for end in r["cuts"][:-1]:
            q = Request(r["request_id"], r["generation"], history, end-history, False, False, history)
            yield (q,), tokens[history:end]
            history = end
        if history != r["history"]:
            raise ValueError("missing prefix chunk")
    req = tuple(Request(**{k:r[k] for k in ("request_id","generation","history","length","decode","last")})
                for r in rows)
    ids = [t for r, tokens in zip(req, sequences(prompts, rows)) for t in tokens[r.history:r.end]]
    yield req, ids


def version(weights, inputs):
    files = ["config.json", "quant_model_weights.safetensors.index.json",
             "quant_model_description.json", "GLM-5.3-Flash_best_practice.yaml"]
    source = Path(__file__).parent
    signature = {p.name: sha256(p.read_bytes()).hexdigest()
                 for p in [inputs, *(weights.root / f for f in files), source/"reference.py",
                           source/"weights.py", source/"protocol.py"]}
    signature.update(torch=torch.__version__, threads=torch.get_num_threads(),
                     seed=torch.initial_seed(), sampling="greedy", backend="cpu")
    return signature


def step(weights, batch, ids, state, path, config, layers=(), previous=None):
    started = monotonic()
    observer = Recorder(batch.batch_id, layers, previous)
    trace = Trace(observer)
    boundary, front = run(weights, batch, ids, state, trace)
    parts = boundary.pack()
    restored = Boundary.unpack(parts)
    for name in ("hidden", "residual", "post", "comb"):
        compare(batch.batch_id, 23, name, getattr(boundary, name), getattr(restored, name))
    middle = monotonic()
    (hidden, logits, feedback), back = run(weights, batch, restored, state, trace, 24, 45)
    ctrl, sample = feedback.pack()
    if Feedback.unpack(batch, ctrl, sample) != feedback:
        raise ValueError("feedback codec")
    plan = trace.budget(batch)
    data = {"input": ids, "hidden": hidden, "logits": logits,
            "control": torch.tensor(list(ctrl), dtype=torch.uint8),
            "samples": torch.tensor(list(sample), dtype=torch.uint8)}
    data.update({f"shard.{i}": t.clone() for i,t in enumerate(parts)})
    data.update({"trace."+k:v for k,v in observer.values.items()})
    data.update({"state."+k:v for group in (front, back) for k,v in group.items()})
    if path:
        write(path, batch, data, config=config, budget=plan, events=observer.events,
              feedback=asdict(feedback))
    state.update(front)
    state.update(back)
    print(json.dumps(dict(batch=batch.batch_id, n=batch.n, y=batch.y,
                          pp0_reference_s=middle-started, pp1_and_save_s=monotonic()-middle,
                          theoretical_ms=plan["batch_ms"], feedback=asdict(feedback))), flush=True)
    return feedback, data, observer.events


def replay(weights, directory, step_id, config):
    batch, data, meta = read(directory / f"{step_id}.safetensors")
    if meta["config"] != config:
        raise ValueError("runtime or weight metadata changed")
    state = {}
    # Only the latest snapshot per request is needed for its KV and recurrent state.
    need = {(r.request_id, r.generation) for r in batch.requests if r.history}
    for i in reversed(range(step_id)):
        if not need:
            break
        prev, tensors, info = read(directory / f"{i}.safetensors")
        if info["config"] != config:
            raise ValueError("different prefix version")
        for r in prev.requests:
            key = r.request_id, r.generation
            if key in need:
                state.update(subdict({k:v for k,v in tensors.items()
                                      if k.startswith(f"state.{r.request_id}.{r.generation}.")}, "state."))
                need.remove(key)
    if need:
        raise ValueError("missing initial state")
    saved = subdict(data, "trace.")
    layers = {int(k.split(".")[0]) for k in saved if k.endswith(".attn.pre")}
    _, actual, events = step(weights, batch, data["input"], state, None, config, layers,
                             (meta["events"], saved))
    if actual.keys() != data.keys() or events != meta["events"]:
        raise ValueError("incomplete replay")
    for name, value in data.items():
        compare(step_id, "end", name, value, actual[name])
    print("exact replay", step_id, len(events), "events", len(actual), "tensors")


def resume(directory, step_id, chunks, config):
    # Only enumerate the frozen tokens. Do not execute a prefix or read its KV.
    for base, (requests, tokens) in enumerate(chunks):
        if len(requests) != 1:
            raise ValueError("--extend requires a single request")
    r = requests[0]
    if step_id < base or not r.sample:
        raise ValueError("--extend requires a completed prompt or decode step")

    def checkpoint(i):
        expected = r if i == base else Request(r.request_id, r.generation, r.end+i-base-1,
                                               1, True, False)
        batch, data, meta = read(directory/f"{i}.safetensors")
        if batch != Batch(i, (expected,)) or meta["config"] != config:
            raise ValueError(f"batch or configuration mismatch at step {i}")
        fb = Feedback.unpack(batch, bytes(data["control"]), bytes(data["samples"]))
        c = fb.commits[0]
        token = int(data["logits"].argmax(1).item())
        if (meta["feedback"] != dict(batch_id=i, commits=[asdict(c)]) or
                fb != Feedback.from_samples(batch, [token], [r.request_id] if token in EOS else [])):
            raise ValueError(f"feedback mismatch at step {i}")
        if c.finished:
            raise ValueError(f"request already finished at step {i}")
        return data, fb

    if step_id > base:
        tokens = [checkpoint(step_id-1)[1].commits[0].token]
    data, feedback = checkpoint(step_id)
    compare(step_id, "start", "input", torch.tensor(tokens, dtype=torch.int32), data["input"])
    state = subdict(data, "state.")
    for layer in range(45):
        key = state_key(r, layer)+"position"
        if key not in state or state[key].item() != feedback.commits[0].position:
            raise ValueError(f"wrong prefix for {key}")
    return state, feedback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", help="case name, or natural-0 to use the unmodified first prompt")
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--keep", type=int, nargs="*", default=[])
    parser.add_argument("--decode", type=int, help="extra autoregressive steps (default 1 with --extend)")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--replay", type=int)
    action.add_argument("--extend", type=int, metavar="STEP", help="continue a saved single-request step")
    parser.add_argument("--sdot", action="store_true", help="Kunpeng CPU integer projections")
    args = parser.parse_args()
    if args.decode is None:
        args.decode = int(args.extend is not None)
    if args.extend is not None and (args.extend < 0 or args.decode < 1):
        parser.error("--extend needs a nonnegative step and a positive --decode count")
    if args.decode and (args.replay is not None or
                        (args.extend is None and not args.case.startswith("natural-"))):
        parser.error("--decode requires a natural prompt or --extend")
    if args.sdot:
        from .int_mm import DotProduct
        with DotProduct() as backend:
            generate(args)
            if backend.calls==0:
                raise RuntimeError("the requested backend was not used")
            print("SDOT projections",backend.calls)
    else:
        generate(args)


def generate(args):
    torch.manual_seed(5300)
    inputs = args.root/"inputs.json"
    prompts, cases = load(inputs)
    natural = args.case.startswith("natural-")
    if natural:
        p = int(args.case.removeprefix("natural-"))
        tokens = prompts[p].tokens()
        chunks = [((Request(p, 1, 0, len(tokens), False, True),), tokens)]
    else:
        chunks = prefill_chunks(prompts, cases[args.case])
    directory = args.root/args.case
    weights = Weights()
    config = version(weights, inputs)
    if args.sdot:
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    if args.replay is not None:
        replay(weights, directory, args.replay, config)
        return
    if args.extend is not None:
        i = args.extend
        state, feedback = resume(directory, i, chunks, config)
    else:
        state = {}
        for i, (requests, tokens) in enumerate(chunks):
            batch = Batch(i, requests)
            feedback, _, _ = step(weights, batch, torch.tensor(tokens, dtype=torch.int32),
                                  state, directory/f"{i}.safetensors", config, args.keep)
    for extra in range(args.decode):
        c = feedback.commits[0]
        if c.finished:
            break
        batch = Batch(i+1+extra, (Request(c.request_id, c.generation, c.position, 1, True, False),))
        ids = torch.tensor([c.token], dtype=torch.int32)
        path = directory/f"{batch.batch_id}.safetensors"
        if args.extend is None:
            feedback, _, _ = step(weights, batch, ids, state, path, config, args.keep)
        else:
            if path.exists():
                raise FileExistsError(path)
            # Publish atomically without replacing a concurrent writer's result.
            with TemporaryDirectory(dir=directory) as tmp:
                temp = Path(tmp)/path.name
                feedback, _, _ = step(weights, batch, ids, state, temp, config, args.keep)
                path.hardlink_to(temp)


if __name__ == "__main__":
    main()
