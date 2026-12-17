"""CPU-only stable pool selection for long independent reference blocks."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

import torch

from . import reference


def _indices(scores):
    """Return exactly the first 512 of a stable descending sort in time order."""
    if not scores.isfinite().all():
        raise ValueError("nonfinite index score")
    values, ids = scores.topk(513, sorted=True)
    if values[511] == values[512]:
        # Nonzero enumerates a one-dimensional array in increasing index
        # order. Use it only when the tie straddles the cutoff.
        above = (scores > values[511]).nonzero().flatten()
        tied = (scores == values[511]).nonzero().flatten()
        ids = torch.cat((above, tied[:512-len(above)]))
    return ids[:512].sort().values


def select(query, weights, pools, history):
    """Keep the original CPU reduction and one GEMV per causal query."""
    if (pools.shape != ((history+len(query))//4, 128)
            or any(t.device.type != "cpu" for t in (query, weights, pools))):
        raise ValueError("expected complete CPU pool history")
    result = torch.full((len(query), min(2051, history+len(query))), -1, dtype=torch.int32)
    combined = (query.float() * weights.float().unsqueeze(-1)).sum(1)
    keys = pools.float()
    offsets = torch.arange(4)
    for t, q in enumerate(combined):
        end = history+t+1
        n = end//4
        if n <= 512:
            result[t,:end] = torch.arange(end)
            continue
        ids = _indices(keys[:n] @ q)
        result[t,:2048] = (4*ids[:,None]+offsets).flatten()
        result[t,2048:2048+end%4] = n*4+offsets[:end%4]
    return result


@contextmanager
def cached_selection():
    """Select a backend once for the standalone CPU producer and all its workers."""
    original = reference.select
    if original is select:
        raise RuntimeError("pool cache already active")
    reference.select = select
    try:
        yield
    finally:
        reference.select = original


def metadata():
    if reference.select is not select:
        return {}
    return {"pool_selection": {"algorithm": "fp32-gemv-stable-cut",
                               "sha256": sha256(Path(__file__).read_bytes()).hexdigest()}}
