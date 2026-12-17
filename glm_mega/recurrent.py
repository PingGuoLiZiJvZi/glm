"""CPU implementation of the FP32 loop in check_kda._replay for one TP rank."""
import ctypes
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(None)
def _kernel():
    path = Path(__file__).resolve().parents[1] / "build/libglm_recurrent.so"
    op = ctypes.CDLL(str(path)).glm_recurrent
    op.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*2 + [ctypes.c_int64]*3
    op.restype = None
    return op


def recurrent(q, k, v, beta, decay, vk):
    """Return a fresh [16,V,K] FP32 state and [T,16,V] BF16 output.

    Q and K must already be normalized and scaled. This handles strided
    QKV views from unbind(1) without copying the entire sequence.
    """
    if any(t.dtype != torch.float32 or t.device.type != "cpu"
           for t in (q, k, v, beta, decay, vk)):
        raise ValueError("expected CPU FP32 recurrence inputs")
    rows = len(q)
    if (not 1 <= rows <= 8192 or beta.shape != (rows, 16) or vk.shape != (16, 128, 128)
            or any(t.shape != (rows, 16, 128) for t in (q, k, v, decay))):
        raise ValueError("expected T x 16 x 128 with a 16 x 128 x 128 VK state")
    qkv = [t if t.stride()[1:] == (128, 1) else t.contiguous() for t in (q, k, v)]
    state = vk.clone(memory_format=torch.contiguous_format)
    output = q.new_empty(q.shape)
    tensors = [*qkv, beta.contiguous(), decay.contiguous(), state, output]
    _kernel()(*(t.data_ptr() for t in tensors), rows, min(8, torch.get_num_threads()),
              *(t.stride(0) for t in qkv))
    # Keep PyTorch's conversion at the original rounding point, before RMS.
    return state, output.bfloat16()
