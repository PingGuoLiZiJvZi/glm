"""Independent mHC split-K projection reference for the 910B4-1.

The caller selects the native torch_npu device. Inputs and return values
are CPU tensors. The standalone fixture forces the Cube order at both
M=21 and M=128 to test partial rows and one full tile in isolation.
"""
import argparse
import os
from pathlib import Path

import torch
from safetensors.torch import save_file

from .protocol import Boundary
from .reference import post_mix
from .snapshot import compare, finite, read
from .weights import PREFIX, Weights


def _bf16(name, value):
    if value.device.type != "cpu" or value.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"{name} must be a CPU BF16 tensor or its FP32 promotion")
    finite(name, value)
    bf = value.bfloat16()
    if value.dtype == torch.float32 and not torch.equal(bf.float(), value):
        raise ValueError(f"{name} was not exactly representable in BF16")
    return bf


def _inputs(flat, fn):
    if (flat.ndim != 2 or not 1 <= len(flat) <= 8192 or flat.size(1) != 16384
            or fn.shape != (24, 16384)):
        raise ValueError("expected mHC residual [M,16384] and unpadded fn [24,16384]")
    return _bf16("residual", flat), _bf16("fn", fn)


@torch.inference_mode()
def partials(flat, fn):
    """Force sixteen independent BF16 x BF16 -> FP32 native projections."""
    x, weight = _inputs(flat, fn)
    weight = torch.nn.functional.pad(weight, (0, 0, 0, 8))
    parts = []
    for a, b in zip(x.split(1024, 1), weight.split(1024, 1)):
        value = torch.mm(a.contiguous().npu(), b.contiguous().npu().T,
                         out_dtype=torch.float32)
        parts.append(value)
    result = torch.stack(parts, dim=1).cpu()
    if result.shape != (len(x), 16, 32) or result.dtype != torch.float32:
        raise ValueError("native mHC partials must be FP32 [M,16,32]")
    finite("mHC partials", result)
    if torch.count_nonzero(result[:, :, 24:]):
        raise ValueError("nonzero padded mHC channels")
    return result


def reduce_partials(partial):
    """Add opposite halves in FP32. Each stage consumes the previous result."""
    if (partial.device.type != "cpu" or partial.dtype != torch.float32
            or partial.ndim != 3 or not 1 <= len(partial) <= 8192
            or partial.shape[1:] != (16, 32)):
        raise ValueError("expected CPU FP32 partials [M,16,32]")
    for half in (8, 4, 2, 1):
        partial = partial[:, :half] + partial[:, half:]
    result = partial[:, 0, :24].contiguous()
    finite("mHC dots", result)
    return result


def split_dot(flat, fn):
    """Use the existing AIV order for short batches and Cube at M >= 65."""
    if flat.ndim == 2 and len(flat) < 65:
        from .check_mhc import _dot
        x, weight = _inputs(flat, fn)
        x = x.float()
        return torch.stack([_dot(x * row) for row in weight.float()], dim=1)
    return reduce_partials(partials(flat, fn))


@torch.inference_mode()
def fixture(source, weights):
    """Return the P128 layer 3 FFN input and two forced-Cube test cases."""
    from .check_mhc import _replay
    from .ordered import div, exp, sqrt

    batch, data, meta = read(source)
    if batch.n != 128:
        raise ValueError("expected the 128-row canonical snapshot")
    boundary = Boundary(*(data["trace.3.attn."+field]
                          for field in ("output", "residual", "post", "comb")))
    residual = post_mix(boundary)
    compare(batch.batch_id, 3, "ffn.residual", data["trace.3.ffn.residual"], residual)
    names = ("ffn_hc.fn", "ffn_hc.scale", "ffn_hc.base", "post_attention_layernorm.weight")
    fn, scale, base, norm = [weights.get(PREFIX+"layers.3."+name, 0, runtime=True)
                             for name in names]
    flat = residual.flatten(1)
    result = dict(flat=flat, fn=fn, scale=scale, base=base, norm=norm)
    for rows in (21, 128):
        # Run distinct native shapes. M=21 must not reuse a truncated M=128 GEMM.
        part = partials(flat[:rows].float(), fn)
        dots = reduce_partials(part)

        def capture(name, value):
            return dots if name == "dots" else value

        pre, post, comb = _replay(residual[:rows], fn, scale, base, norm,
                                  exp=exp, sqrt=sqrt, div=div, capture=capture)
        for name, value in (("partial", part), ("dots", dots), ("pre", pre),
                            ("post", post), ("comb", comb.flatten(1))):
            finite(name, value)
            result[f"{rows}.{name}"] = value.contiguous()
    return result, meta["events"]["3.ffn.residual"][2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("/runs/P128/0.safetensors"))
    parser.add_argument("--output", type=Path, default=Path("/runs/mhc-cube-ref.safetensors"))
    args = parser.parse_args()
    import torch_npu
    torch.npu.set_device(0)
    result, digest = fixture(args.source, Weights())
    save_file(result, str(args.output), metadata=dict(source=str(args.source),
              residual_sha256=digest, order="16xK1024 FP32 half sums, forced Cube"))
    if "GLM_UID" in os.environ and "GLM_GID" in os.environ:
        os.chown(args.output, int(os.environ["GLM_UID"]), int(os.environ["GLM_GID"]))
    print(args.output, "layer 3 FFN", digest, {k:tuple(v.shape) for k,v in result.items()})


if __name__ == "__main__":
    main()
