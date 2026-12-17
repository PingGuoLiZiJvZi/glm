"""CPU replay of check_dsa._attention with packed, caller-supplied Exp."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def _kernels():
    path = Path(__file__).resolve().parents[1] / "build/libglm_attention.so"
    lib = ctypes.CDLL(str(path))
    logits, reduce = lib.glm_attention_logits, lib.glm_attention_reduce
    for op, pointers in ((logits, 5), (reduce, 6)):
        op.argtypes = [ctypes.c_void_p]*pointers + [ctypes.c_int]*4
        op.restype = None
    return logits, reduce


def _layout(counts):
    """Concatenate the original Exp calls, without adding any tail lanes.

    The original loop visits batches of 32 rows, then tiles, then ascending
    live counts. Equal lengths keep their original row and head order.
    """
    rows = torch.arange(len(counts))
    tiles = torch.arange((int(counts.max()) + 31) // 32)
    live = (counts[:, None] - 32 * tiles).clamp(0, 32)
    order = ((rows[:, None] // 32 * len(tiles) + tiles) * 33 + live)
    order = order.flatten().argsort(stable=True)
    sizes = (16 * (live + ((tiles > 0) & (live > 0)))).flatten()[order]
    ends = sizes.cumsum(0)
    offsets = torch.empty_like(ends)
    offsets[order] = ends - sizes
    meta = torch.cat((counts[:, None], offsets.view_as(live)), 1).int()
    return meta, int(ends[-1])


def _chunk(q, kv, selected, exp, workers=8):
    counts = (selected >= 0).sum(1)
    live = torch.arange(selected.size(1)) < counts[:, None]
    if (not int(counts.min()) or int(counts.max()) > 2051
            or (live != (selected >= 0)).any() or int(selected.max()) >= len(kv)):
        raise ValueError("expected a nonempty, in-range selection before padding")
    meta, size = _layout(counts)
    args = (len(q), selected.size(1), meta.size(1), min(workers, torch.get_num_threads()))
    logits, reduce = _kernels()
    scores = torch.empty(size, dtype=torch.float32)
    x = q.float().contiguous()
    logits(x.data_ptr(), kv.data_ptr(), selected.data_ptr(), meta.data_ptr(),
           scores.data_ptr(), *args)
    weights = exp(scores)
    if (weights.shape != scores.shape or weights.dtype != torch.float32
            or weights.device.type != "cpu"):
        raise ValueError("Exp must return matching CPU FP32 values")
    weights = weights.resolve_neg().contiguous()
    denom = x.new_empty((len(x), 16, 1))
    acc = torch.empty_like(x, memory_format=torch.contiguous_format)
    reduce(kv.data_ptr(), selected.data_ptr(), meta.data_ptr(), weights.data_ptr(),
           denom.data_ptr(), acc.data_ptr(), *args)
    return denom, acc


def attention(q, kv, selected, exp, *, workers=8):
    """Return [N,16,512] BF16. Exp receives one flat FP32 tensor per chunk.

    A chunk of 128 rows needs at most 128*16*(2051+64) FP32 lanes per
    callback tensor. Peak evolution is independent of Exp and weighted sums.
    """
    if (not 1 <= workers <= 16 or any(t.device.type != "cpu" for t in (q, kv, selected))
            or q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16
            or selected.dtype != torch.int32 or q.ndim != 3 or q.shape[1:] != (16, 512)
            or not 1 <= len(q) <= 8192 or kv.ndim != 2 or kv.size(1) != 512
            or not 1 <= len(kv) <= 1 << 20 or selected.ndim != 2
            or len(selected) != len(q) or not 1 <= selected.size(1) <= 2056):
        raise ValueError("expected CPU BF16 Q [N,16,512], KV [L,512] and INT32 positions")
    kv = kv.resolve_neg().contiguous()
    selected = selected.resolve_neg().contiguous()
    out = torch.empty_like(q)
    for start in range(0, len(q), 128):
        rows = slice(start, start+128)
        denom, acc = _chunk(q[rows], kv, selected[rows], exp, workers)
        out[rows] = (acc * denom.reciprocal()).to(torch.bfloat16)
    return out
