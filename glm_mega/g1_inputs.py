"""Extra G1 CPU batches, derived from the frozen benchmark prompts.

OMP_NUM_THREADS=12 ./cpu.sh python3 -m glm_mega.g1_inputs --sdot --cases G1-D3,G1-M129

Prepare missing 4096-token prefixes separately with shared_prefix --indices.
The case directories contain ordinary oracle snapshots. No change to inputs.json
or its runtime signature is required.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import torch

from . import oracle
from .inputs import load, schedule
from .int_mm import DotProduct
from .protocol import Batch, Request
from .shared_prefix import _SHAPES, _link, _publish, _read_prefix
from .weights import Weights


CASES = ("G1-D3", "G1-D9", "G1-D17", "G1-D33", "G1-D63",
         "G1-M65", "G1-M127", "G1-M129", "G1-M8191")


def step_id(name):
    """Each decode owner has one earlier singleton prefill batch."""
    if name not in CASES:
        raise ValueError(f"unknown G1 case {name!r}")
    return int(name[4:]) if name.startswith("G1-D") else 32


def _rows(prompts, frozen, name):
    rows = frozen[name]
    if rows != schedule(name, _SHAPES[name], prompts):
        raise ValueError(f"{name} frozen request or token digest mismatch")
    return rows


def _fresh(prompts, frozen, name):
    count = step_id(name)
    if name.startswith("G1-D"):
        return {}
    # Use the same incoming queue as control_coverage_test.g1_g2 for 129.
    # Its second prompt must have one more token after the 80-row cut.
    if name == "G1-M129":
        return {(32, 1): prompts[32].tokens(17), (33, 1): prompts[33].tokens(81)}
    row = _rows(prompts, frozen, "M8192")[count]
    return {(row["request_id"], row["generation"]): prompts[row["prompt"]].tokens(row["total"])}


def prefill_tokens(root, name):
    """Full prompt queues for prefix.seed, including the final 17-token owner."""
    return _fresh(*load(Path(root)/"inputs.json"), name)


def plan(prompts, frozen, name):
    """Return the measured batch and its exact unpadded teacher-forced input."""
    count = step_id(name)
    rows = _rows(prompts, frozen, "D64")[:count]
    *_, (decoded, ids) = oracle.prefill_chunks(prompts, rows)
    requests = list(decoded)
    n = int(name[4:])
    for (owner, generation), tokens in _fresh(prompts, frozen, name).items():
        length = min(n-len(ids), len(tokens))
        requests.append(Request(owner, generation, 0, length, False, length == len(tokens)))
        ids.extend(tokens[:length])
    batch = Batch(count, tuple(requests))
    samples = (*range(32), 48) if name == "G1-M129" else tuple(range(count))
    if batch.n != n or batch.sample_rows != samples or len(ids) != n:
        raise ValueError(f"{name} inconsistent cuts or sampling rows")
    return batch, torch.tensor(ids, dtype=torch.int32)


def prefix_path(root, i):
    path = root/"prefix-4096"/f"{i}.safetensors"
    if i == 0 and not path.exists():
        path = root/"D1/0.safetensors"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}, generate with shared_prefix --indices {i}")
    return path


def prefixes(root, prompts, frozen, count, config):
    """Yield each verified D64 singleton path and its 45-layer CPU state."""
    if not 1 <= count <= 64:
        raise ValueError("expected 1..64 prefix owners")
    rows = _rows(prompts, frozen, "D64")[:count]
    chunks = oracle.prefill_chunks(prompts, rows)
    for i in range(count):
        requests, tokens = next(chunks)
        path = prefix_path(root, i)
        ids = torch.tensor(tokens, dtype=torch.int32)
        yield path, _read_prefix(path, Batch(i, requests), ids, config)


def generate(root, names, backend=None):
    if not names or len(names) != len(set(names)):
        raise ValueError("expected distinct G1 case names")
    torch.manual_seed(5300)
    inputs = root/"inputs.json"
    prompts, frozen = load(inputs)
    jobs = {}
    for name in names:
        path = root/name/f"{step_id(name)}.safetensors"
        if path.exists():
            raise FileExistsError(path)
        jobs[path] = plan(prompts, frozen, name)
    count = max(batch.batch_id for batch, _ in jobs.values())
    for i in range(count):
        prefix_path(root, i)
    weights = Weights()
    config = oracle.version(weights, inputs)
    if backend:
        config.update(integer_backend="sdot",
                      integer_library=sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest())
    saved = list(prefixes(root, prompts, frozen, count, config))
    for path, (batch, ids) in jobs.items():
        path.parent.mkdir(exist_ok=True)
        state = {}
        for i, (source, initial) in enumerate(saved[:batch.batch_id]):
            _link(source, path.parent/f"{i}.safetensors")
            state.update(initial)
        print(f"generating {path} N={batch.n} B={batch.graph} Y={batch.y}", flush=True)
        _publish(path, weights, batch, ids, state, config, backend)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/runs"))
    parser.add_argument("--cases", required=True, help="comma-separated subset of " + ",".join(CASES))
    parser.add_argument("--sdot", action="store_true")
    args = parser.parse_args()
    names = [s.strip() for s in args.cases.split(",")]
    with DotProduct() if args.sdot else nullcontext() as backend:
        generate(args.root, names, backend)


if __name__ == "__main__":
    main()
