"""Kunpeng CPU signed INT8 projection. Build with ./cpu.sh bash cpu/build.sh."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def _kernel():
    # Linux arm64 AT_HWCAP / HWCAP_ASIMDDP
    if not ctypes.CDLL(None).getauxval(16) & (1 << 20):
        raise RuntimeError("ASIMDDP is required")
    path = Path(__file__).resolve().parents[1] / "build/libglm_int_mm.so"
    op = ctypes.CDLL(str(path)).glm_int_mm
    op.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4
    op.restype = None
    return op


def int_mm(x, weight_t):
    """Return int32 [M,N] from CPU int8 [M,K] @ [K,N]. No scale or cast."""
    if any(t.ndim != 2 or t.dtype != torch.int8 or t.device.type != "cpu" for t in (x, weight_t)):
        raise ValueError("expected two CPU INT8 matrices")
    m, k = x.shape
    n = weight_t.shape[1]
    if (k != weight_t.shape[0] or k % 16 or n % 8 or not 0 < k < 2**17
            or n == 0 or max(k*n, (m+7)*k, (m+7)*n) >= 2**31):
        raise ValueError("expected aligned model projection, K multiple of 16 and N multiple of 8")
    if not m:
        return x.new_empty((0, n), dtype=torch.int32)
    x, weight = x.contiguous(), weight_t.T.contiguous()
    padded = m if m <= 4 else (m+7)//8*8
    out = x.new_empty((padded, n), dtype=torch.int32)
    scratch = x.new_empty((padded, k)) if m > 4 else None
    _kernel()(x.data_ptr(), weight.data_ptr(), out.data_ptr(),
              scratch.data_ptr() if scratch is not None else None,
              m, k, n, min(12, torch.get_num_threads()))
    return out[:m]


class DotProduct(torch.overrides.TorchFunctionMode):
    """Opt in for CPU references only. Do not change global PyTorch dispatch."""
    def __init__(self):
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch._int_mm:
            if kwargs:
                raise ValueError("expected a two-operand projection")
            self.calls += 1
            return int_mm(*args)
        return func(*args, **(kwargs or {}))
