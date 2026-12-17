"""Generate each independent D/M prefix once, then run the frozen final batches.

OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.shared_prefix --sdot --indices 0-31,34
OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.shared_prefix --sdot --cases D2,D4,M128

Ranges are inclusive. Separate workers may request disjoint ranges. A case
requires all its prefixes, either already saved or requested with --indices.
"""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import oracle
from .budget import cases
from .inputs import load, schedule
from .int_mm import DotProduct
from .protocol import Batch, Feedback
from .reference import state_key
from .snapshot import compare, read
from .weights import Weights


_SHAPES = {name:req for name, req, _ in cases() if name.startswith(("D", "M"))}


def indices(value):
    result = []
    for part in value.split(","):
        start, sep, end = part.strip().partition("-")
        if not start.isdecimal() or (sep and not end.isdecimal()):
            raise ValueError(f"invalid prefix index {part!r}")
        lo, hi = int(start), int(end or start)
        if not 0 <= lo <= hi < 64:
            raise ValueError("expected an inclusive range in 0..63")
        result.extend(range(lo, hi+1))
    if len(set(result)) != len(result):
        raise ValueError("duplicate prefix index")
    return result


def _layout(layer):
    if layer % 4 == 3:
        return {"kv": ((4096, 512), torch.bfloat16), "pools": ((1024, 128), torch.bfloat16),
                "tail": ((0, 2, 128), torch.float32)}
    return {"conv": ((3, 3, 64, 128), torch.bfloat16), "vk": ((64, 128, 128), torch.float32)}


def _read_prefix(path, expected, tokens, config):
    batch, data, info = read(path)
    if batch != expected or info["config"] != config:
        raise ValueError(f"{path} prefix batch or configuration mismatch")
    compare(batch.batch_id, "prefix", "input", tokens, data["input"])
    fb = Feedback.unpack(batch, bytes(data["control"]), bytes(data["samples"]))
    if (fb != Feedback.from_samples(batch, []) or
            info["feedback"] != dict(batch_id=batch.batch_id, commits=[asdict(fb.commits[0])])):
        raise ValueError(f"{path} prefix feedback mismatch")
    req, = batch.requests
    state = oracle.subdict(data, "state.")
    expected_keys = set()
    for layer in range(45):
        key = state_key(req, layer)
        pos = state[key+"position"]
        expected_keys.add(key+"position")
        if pos.dtype != torch.int32 or pos.shape != (1,) or pos.item() != req.end:
            raise ValueError(f"{path} invalid position for {key}")
        for name, (shape, dtype) in _layout(layer).items():
            field = state[key+name]
            expected_keys.add(key+name)
            if field.shape != shape or field.dtype != dtype:
                raise ValueError(f"{path} invalid state for {key}{name}")
    if state.keys() != expected_keys:
        raise ValueError(f"{path} unexpected prefix state")
    return state


def _link(source, dest):
    try:
        dest.hardlink_to(source)
    except FileExistsError:
        if not dest.samefile(source):
            raise


def _publish(path, weights, batch, ids, state, config, backend):
    """oracle.step writes only into a private directory. Never replace an existing file."""
    if path.exists():
        raise FileExistsError(path)
    with TemporaryDirectory(dir=path.parent) as tmp:
        new = Path(tmp)/path.name
        before = backend.calls if backend else 0
        oracle.step(weights, batch, ids, state, new, config)
        if backend and backend.calls == before:
            raise RuntimeError("the requested SDOT backend was not used")
        path.hardlink_to(new)


def generate(root, selected, names, backend=None):
    torch.manual_seed(5300)
    inputs = root/"inputs.json"
    prompts, frozen = load(inputs)

    def chunks(name):
        rows = frozen[name]
        if rows != schedule(name, _SHAPES[name], prompts):
            raise ValueError(f"{name} frozen request or token digest mismatch")
        return list(oracle.prefill_chunks(prompts, rows))

    # The original oracle gives request i a singleton prefix batch numbered i.
    # Confirm this exact sequence for every case, including the mixed prompt.
    prefixes = chunks("D64")[:-1]
    finals = {}
    required = 0
    for name in names:
        parts = chunks(name)
        step = len(parts)-1
        if parts[:-1] != prefixes[:step]:
            raise ValueError(f"{name} prefix sequence differs from D64")
        path = root/name/f"{step}.safetensors"
        if path.exists():
            raise FileExistsError(path)
        finals[path] = (step, *parts[-1])
        required = max(required, step)

    store = root/"prefix-4096"
    store.mkdir(exist_ok=True)
    original = root/"D1/0.safetensors"
    needed = list(dict.fromkeys([*selected, *range(required)]))
    # Check the existing D1 configuration even for workers assigned only high indices.
    if original.exists():
        needed = [0, *(i for i in needed if i)]
    weights = Weights()
    config = oracle.version(weights, inputs)
    if backend:
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())

    states = {}
    for i in needed:
        requests, tokens = prefixes[i]
        batch, ids = Batch(i, requests), torch.tensor(tokens, dtype=torch.int32)
        path = store/f"{i}.safetensors"
        if i == 0 and original.exists():
            state = _read_prefix(original, batch, ids, config)
            if i in selected or required:
                _link(original, path)
        else:
            if not path.exists():
                if i not in selected:
                    raise FileNotFoundError(f"{path} missing, generate with --indices {i}")
                _publish(path, weights, batch, ids, {}, config, backend)
            state = _read_prefix(path, batch, ids, config)
        if i < required:
            states[i] = state
        print(f"verified prefix {i}", flush=True)

    for path, (step, requests, tokens) in finals.items():
        path.parent.mkdir(exist_ok=True)
        state = {}
        for i in range(step):
            _link(store/f"{i}.safetensors", path.parent/f"{i}.safetensors")
            # Each oracle step receives a private mapping. The reference clones
            # committed recurrent matrices and appends to immutable KV tensors.
            state.update(states[i])
        print(f"generating {path}", flush=True)
        _publish(path, weights, Batch(step, requests), torch.tensor(tokens, dtype=torch.int32),
                 state, config, backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--indices", type=indices, default=[])
    parser.add_argument("--cases", help="comma-separated D/M cases, e.g. D2,M128")
    parser.add_argument("--sdot", action="store_true")
    args = parser.parse_args()
    names = [n.strip() for n in args.cases.split(",")] if args.cases else []
    if not (names or args.indices):
        parser.error("supply --indices or --cases")
    if len(set(names)) != len(names) or set(names) - _SHAPES.keys():
        parser.error("expected distinct D/M cases")
    with DotProduct() if args.sdot else nullcontext() as backend:
        generate(args.root, args.indices, names, backend)


if __name__ == "__main__":
    main()
