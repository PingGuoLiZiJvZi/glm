"""Compare the CPU FP32 recurrence to the original PyTorch order bit for bit."""
from pathlib import Path
import unittest

import torch

from glm_mega.check_kda import _reduce
from glm_mega.recurrent import recurrent


def torch_loop(q, k, v, beta, decay, vk):
    state = vk.clone()
    out = torch.empty_like(v, dtype=torch.bfloat16)
    for t in range(len(q)):
        state *= decay[t, :, None]
        delta = (v[t] - _reduce(state * k[t, :, None])) * beta[t, :, None]
        state += delta[:, :, None] * k[t, :, None]
        out[t] = _reduce(state * q[t, :, None])
    return state, out


def inputs(rows):
    rng = torch.Generator().manual_seed(5300)
    q, k, v = torch.randn(rows, 3, 16, 128, generator=rng).bfloat16().float().unbind(1)
    q /= 128
    k /= 128**.5
    beta = torch.rand(rows, 16, generator=rng)
    decay = torch.rand(rows, 16, 128, generator=rng)
    vk = torch.randn(16, 128, 128, generator=rng)
    return q, k, v, beta, decay, vk


@unittest.skipUnless((Path(__file__).resolve().parents[1] / "build/libglm_recurrent.so").is_file(),
                     "build with ./cpu.sh bash cpu/build_recurrent.sh")
class RecurrentTest(unittest.TestCase):
    def test_continuation(self):
        *args, vk = inputs(21)
        initial = vk.clone()
        expected, raw = torch_loop(*args, vk)
        prefix, a = recurrent(*(t[:20] for t in args), vk)
        actual, b = recurrent(*(t[20:] for t in args), prefix)
        self.assertTrue(torch.equal(vk, initial))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(b.dtype, torch.bfloat16)
        self.assertTrue(torch.equal(expected.view(torch.int32), actual.view(torch.int32)))
        self.assertTrue(torch.equal(raw.view(torch.int16), torch.cat((a, b)).view(torch.int16)))

    def test_bf16_ties(self):
        q, k, v, beta, decay, vk = inputs(1)
        q.zero_()[..., 0] = 1
        k.zero_()
        vk[:, 0, 0] = 1 + 2**-8
        vk[:, 1, 0] = 1 + 3*2**-8
        state, y = recurrent(q, k, v, beta, decay.fill_(1), vk)
        self.assertTrue(torch.equal(state, vk))
        self.assertTrue((y[:, :, 0] == 1).all())
        self.assertTrue((y[:, :, 1] == 1 + 2**-6).all())
