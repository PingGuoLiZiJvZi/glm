"""Independent FP32 scores in the ordered indexer's pairwise reduction order."""
import ctypes as c
from functools import lru_cache
from pathlib import Path

import torch
from .pool_cache import _indices


LIBRARY = Path(__file__).resolve().parents[1]/"build/libglm_ordered_pool.so"


@lru_cache(None)
def _kernel():
    fn = c.CDLL(str(LIBRARY)).glm_pool_scores
    fn.argtypes = [c.c_void_p]*3 + [c.c_int]*4
    fn.restype = None
    return fn


def scores(query, keys, history):
    """At most 32 independent queries. Never read a future pool."""
    n = len(query)
    width = (history+n)//4
    if (not 1 <= n <= 32 or not 0 <= history <= (1<<20)-n
            or query.shape != (n,128) or keys.shape != (width,128)
            or any(x.device.type != "cpu" or x.dtype != torch.float32 or not x.is_contiguous()
                   for x in (query,keys))):
        raise ValueError("expected contiguous CPU FP32 queries and complete pool prefix")
    out = torch.empty(n,width,dtype=torch.float32)
    _kernel()(query.data_ptr(),keys.data_ptr(),out.data_ptr(),n,history,width,
              min(12, torch.get_num_threads()))
    return out


def audit_scores(query, keys, positions):
    """Score sparse audit rows in causal runs without a [rows,pools,128] product."""
    where = positions.tolist()
    if (not where or where != sorted(set(where)) or len(query) != len(where)
            or len(keys) != (where[-1]+1)//4):
        raise ValueError("expected increasing absolute pool query positions")
    out = torch.full((len(query),len(keys)), -torch.inf)
    first = 0
    while first < len(query):
        stop = first+1
        while (stop < min(len(query),first+32)
               and where[stop] == where[stop-1]+1):
            stop += 1
        width = (where[stop-1]+1)//4
        raw = scores(query[first:stop].contiguous(), keys[:width], where[first])
        for row in range(first,stop):
            visible = (where[row]+1)//4
            out[row,:visible] = raw[row-first,:visible]
        first = stop
    return out


def select(query, pools, history):
    """Batch materialization only. Apply the stable cutoff independently per row."""
    n = len(query)
    if (query.shape != (n,128) or pools.shape != ((history+n)//4,128)
            or pools.dtype != torch.bfloat16 or not 1 <= n <= 8192):
        raise ValueError("expected 128-channel query and BF16 pool cache")
    result = torch.full((n,2056),-1,dtype=torch.int32)
    keys = pools.float().contiguous()
    offsets = torch.arange(4)
    for first in range(0,n,32):
        stop = min(n,first+32)
        raw = scores(query[first:stop].contiguous(),keys[:(history+stop)//4],history+first)
        for t in range(first,stop):
            end = history+t+1
            count = end//4
            if count <= 512:
                result[t,:end] = torch.arange(end)
            else:
                ids = _indices(raw[t-first,:count])
                result[t,:2048] = (4*ids[:,None]+offsets).flatten()
                result[t,2048:2048+end%4] = 4*count+offsets[:end%4]
    return result


def block_select(query,pools,history):
    """Use the same score kernel on 32 consecutive queries and sort by tile."""
    n=len(query)
    if n<32 or 0<history<2048:
        return select(query,pools,history)
    if (query.shape!=(n,128) or pools.shape!=((history+n)//4,128) or n>8192
            or history<0 or history+n>1<<20
            or pools.dtype!=torch.bfloat16):
        raise ValueError("invalid index panel")
    keys=pools.float().contiguous()
    indices=torch.full((n,2056),-1,dtype=torch.int32)
    upto=0 if history else min(n,2048)
    col=torch.arange(upto,dtype=torch.int32)
    indices[:upto,:upto]=torch.where(col<=col[:,None],col,-1)
    delta=torch.arange(4,dtype=torch.int32)
    for first in range(upto,n,32):
        stop=min(first+32,n)
        # The retained G2 split is inside a four-position pool. Visibility
        # and the final 0..3 keys are absolute positions in this owner's KV.
        end=torch.arange(history+first+1,history+stop+1,dtype=torch.int32)[:,None]
        width=(history+stop)//4
        raw=scores(query[first:stop].contiguous(),keys[:width],history+first)
        future=torch.arange(width)>=end//4
        raw.masked_fill_(future,0.)
        if not raw.isfinite().all():
            raise ValueError("nonfinite index score")
        raw.masked_fill_(future,-torch.inf)
        order=raw.argsort(dim=1,descending=True,stable=True)
        ids=order[:,:512].sort(1).values
        indices[first:stop,:2048]=(4*ids[:,:,None]+delta).flatten(1)
        indices[first:stop,2048:2052]=torch.where(delta<end%4,4*(end//4)+delta,-1)
    return indices
