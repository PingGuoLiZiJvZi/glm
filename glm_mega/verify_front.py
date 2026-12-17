"""Read back a completed PP0 batch outside its timing window.

The ordered reference stores KDA heads by rank and DSA state by request
ordinal. A verified snapshot uses the logical state keys of oracle.step.
"""
import ctypes as c
from collections import deque
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from math import prod
from operator import index
import os
from pathlib import Path

import torch

from .protocol import ROW_BYTES
from .reference import state_key
from .snapshot import compare as compare_detail, read, write


def _checker(library):
    """One pass over large host tensors. Use the detailed check on any mismatch."""
    equal = library.glm_finite_equal
    equal.argtypes = c.c_void_p, c.c_void_p, c.c_size_t, c.c_uint
    equal.restype = c.c_bool

    def compare(batch_id, layer, name, expected, actual):
        if (expected.dtype not in (torch.bfloat16, torch.float32)
                or expected.dtype != actual.dtype or expected.shape != actual.shape
                or expected.device.type != "cpu" or actual.device.type != "cpu"
                or not expected.is_contiguous() or not actual.is_contiguous()):
            return compare_detail(batch_id, layer, name, expected, actual)
        if not equal(expected.data_ptr(), actual.data_ptr(), expected.nbytes, expected.element_size()):
            compare_detail(batch_id, layer, name, expected, actual)
            raise RuntimeError(f"host byte check disagrees at {batch_id}/{layer}/{name}")
    return compare


def _gather(dev, ptr, blocks, unit, rows, shape, dtype):
    """Gather slots or pages in logical order. Trim the final DMA to live rows."""
    if not rows:
        return torch.empty((0, *shape), dtype=dtype)
    stride = unit * prod(shape) * dtype.itemsize
    count = (rows + unit - 1) // unit
    result = None
    first = 0
    while first < count:
        end = first + 1
        while end < count and blocks[end] == blocks[end - 1] + 1:
            end += 1
        start, stop = first * unit, min(end * unit, rows)
        piece = dev.get(ptr + blocks[first] * stride, (stop - start, *shape), dtype)
        if first == 0 and end == count:
            return piece
        if result is None:
            result = torch.empty((rows, *shape), dtype=dtype)
        result[start:stop].copy_(piece)
        first = end
    return result


def _pages(p, table, batch, slots):
    # Each physical page holds both 128 KV rows and 32 complete pools.
    used = set()
    pages = []
    for slot, req in zip(slots, batch.requests):
        n = (req.end + 127) // 128
        ids = table[slot, :n].tolist()
        if len(ids) != n or min(ids) < 0 or len(set(ids)) != n or used.intersection(ids):
            raise ValueError(f"rank={p.r} slot={slot} invalid or aliased PP0 pages")
        used.update(ids)
        pages.append(ids)
    return pages


def _dsa(p, layer, pages, addresses, batch, slots, allocations):
    kv, pools, tails = addresses
    # Reject corrupt page IDs before turning them into readback addresses.
    extent = 1 + max(max(ids) for ids in pages)
    for ptr, size in ((kv, extent * 128 * 1024), (pools, extent * 32 * 256),
                      (tails, (max(slots) + 1) * 3072)):
        if ptr in allocations and size > allocations[ptr]:
            raise ValueError(f"rank={p.r} layer={layer} PP0 cache exceeds allocation")
    for j, (slot, req, ids) in enumerate(zip(slots, batch.requests, pages)):
        yield j, "kv", _gather(p.dev, kv, ids, 128, req.end, (512,), torch.bfloat16)
        yield j, "pools", _gather(p.dev, pools, ids, 32, req.end // 4, (128,), torch.bfloat16)
        yield j, "tail", _gather(p.dev, tails, (slot,), 3, req.end % 4, (2, 128), torch.float32)


def _logical(batch):
    # A replay can have a new publication ID and a different physical layout.
    return (batch.graph, batch.row_map, tuple(replace(r, pages=()) for r in batch.requests))


def _persist(path, batch, tensors, metadata):
    write(path, batch, tensors, **metadata)
    if "GLM_UID" in os.environ and "GLM_GID" in os.environ:
        os.chown(path, int(os.environ["GLM_UID"]), int(os.environ["GLM_GID"]))


@contextmanager
def pending_snapshots():
    """Keep verified, independently owned CPU readbacks until devices are released."""
    pending = deque()
    try:
        yield pending
    finally:
        # Preserve publication order, including a final return to the same case.
        while pending:
            _persist(*pending.popleft())


def verify(programs, batch, directory, step, *, save=True, slots=None, frozen=None, bank=0,
           transient=None):
    """Check all four ranks against ordered-{step} and return its timing budget.

    bank is the published payload bank, separate from the physical request
    slots[j] associated with batch.requests[j]. Only publish
    pp0-{step} after every state, routing decision and shard passes exactly.
    """
    directory = Path(directory)
    programs = sorted(programs, key=lambda p: p.r)
    if [p.r for p in programs] != list(range(4)):
        raise ValueError("PP0 verification requires TP ranks 0 through 3")
    if any(not 0 <= bank < len(p.shards) for p in programs):
        raise ValueError("invalid PP0 boundary bank")
    compare = _checker(programs[0].dev.library)
    count = len(batch.requests)
    slots = tuple(range(count)) if slots is None else tuple(map(index, slots))
    if (len(slots) != count or len(set(slots)) != count or min(slots) < 0
            or any(max(slots) >= p.slots for p in programs)):
        raise ValueError("invalid PP0 request slots")
    source = directory / f"ordered-{step}.safetensors"
    expected, ref, meta = read(source) if frozen is None else frozen
    if _logical(batch) != _logical(expected):
        raise ValueError(f"batch={batch.batch_id} logical batch differs from {source}")

    # Recheck the installed shared binary against the immutable handoff.
    # No replacement state needs assembling when the sender was already saved.
    workers = getattr(programs[0], "handoff_workers", None)
    if workers is not None:
        def check_rank(p):
            earlier = None if transient is None else transient[p.r]
            ids = p.dev.get(p.ids, (batch.n,), torch.int32) if earlier is None else earlier["input"]
            compare(batch.batch_id, 0, f"{p.r}.input", ref["input"], ids)
            verify_state([p],batch,slots,ref,range(24),compare,transient=earlier)
            name = f"shard.{p.r}"
            value = p.dev.get(p.shards[bank], (batch.n * ROW_BYTES // 4,), torch.uint8)
            compare(batch.batch_id, 23, name, ref[name], value)
        list(workers.map(check_rank, programs))
        return meta["budget"]

    result = {}
    for p in programs:
        ids = p.dev.get(p.ids, (batch.n,), torch.int32)
        compare(batch.batch_id, 0, f"{p.r}.input", ref["input"], ids)
        if save and p.r == 0:
            result["input"] = ids
    verify_state(programs,batch,slots,ref,range(24),compare,result if save else None)
    for p in programs:
        name = f"shard.{p.r}"
        value = p.dev.get(p.shards[bank], (batch.n * ROW_BYTES // 4,), torch.uint8)
        compare(batch.batch_id, 23, name, ref[name], value)
        if save:
            result[name] = value
    if save:
        path = directory / f"pp0-{step}.safetensors"
        library = Path(getattr(getattr(programs[0].dev, "library", None), "_name", "build/libglm_mega.so"))
        metadata = dict(slots=slots, reference=source.name, reference_batch=expected.batch_id,
                        config=meta["source"], code=meta["code"], budget=meta["budget"],
                        library_sha256=sha256(library.read_bytes()).hexdigest())
        pending = getattr(programs[0], "pending_snapshots", None)
        if pending is None:
            _persist(path, batch, result, metadata)
        else:
            pending.append((path, batch, result, metadata))
    return meta["budget"]

def transient_rows(p, n):
    """Keep PP0's input and per-row decisions before the next G3 dispatch."""
    values = {"input":p.dev.get(p.ids,(n,),torch.int32)}
    for (layer,field),ptr in p.audit.items():
        dtype = torch.float32 if field=="prob" else torch.int32
        width = 2056 if field=="selected" else 8
        values[f"{layer}.{field}"]=p.dev.get(ptr,(n,width),dtype)
    return values


def verify_state(programs,batch,slots,ref,layers,compare,result=None,*,transient=None):
    """Compare local KDA heads, owner pages, selected rows and routed experts."""
    shared, allocations = {}, {}
    count = len(batch.requests)
    save = result is not None
    for p in programs:
        allocations[p.r] = dict(getattr(p.dev, "memory", ()))
        if not p.caches:
            table = p.dev.get(p.page_ptr, (p.slots, 8192), torch.int32)
            shared[p.r] = _pages(p, table, batch, slots)

    for layer in layers:
        keys = ["state." + state_key(req, layer) for req in batch.requests]
        if save:
            for key, req in zip(keys, batch.requests):
                result[key + "position"] = torch.tensor([req.end], dtype=torch.int32)
        if layer % 4 == 3:
            for p in programs:
                if p.caches:
                    _, table, *addresses = p.caches[layer]
                    pages = _pages(p, table, batch, slots)
                else:
                    addresses = p.pages_by_layer[layer]
                    pages = shared[p.r]
                if save and (p.caches or layer == layers.start+3):
                    tag = str(layer) if p.caches else "shared"
                    result[f"pages.{p.r}.{tag}"] = torch.tensor(
                        [page for ids in pages for page in ids], dtype=torch.int32)
                for j, field, value in _dsa(p, layer, pages, addresses, batch, slots, allocations[p.r]):
                    name = f"{p.r}.{layer}.{field}.{j}"
                    compare(batch.batch_id, layer, name, ref[name], value)
                    if save and p.r == 0:
                        result[keys[j] + field] = value
        else:
            for field, axis in (("conv", 2), ("vk", 0)):
                parts = []
                for p in programs:
                    ptr, shape, dtype = p.state[f"{layer}.{field}"]
                    name = f"{p.r}.{layer}.{field}"
                    if shape[0] != p.slots:
                        raise ValueError(f"{name} incorrect slot capacity")
                    value = _gather(p.dev, ptr, slots, 1, count, shape[1:], dtype)
                    compare(batch.batch_id, layer, name, ref[name], value)
                    if save:
                        parts.append(value)
                if save:
                    for j, key in enumerate(keys):
                        result[key + field] = torch.cat([v[j] for v in parts], dim=axis)

        if layer >= 3:
            fields = [("ids", 8, torch.int32), ("prob", 8, torch.float32)]
            if layer % 4 == 3:
                fields.insert(0, ("selected", 2056, torch.int32))
            for field, width, dtype in fields:
                name = f"{layer}.{field}"
                for p in programs:
                    value = (p.dev.get(p.audit[layer, field], (batch.n, width), dtype)
                             if transient is None else transient[name])
                    compare(batch.batch_id, layer, f"{p.r}.{name}", ref[name], value)
