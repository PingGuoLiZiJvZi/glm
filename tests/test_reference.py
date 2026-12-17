"""CPU operator checks with fixed inputs. No checkpoint or device required."""
import unittest

import torch

from glm_mega.budget import layer_load, old_positions
from glm_mega.protocol import Boundary
from glm_mega.reference import (
    BASE, BF, Layer, Trace, attend, causal_conv, compress, dynamic, post_mix,
    pre_mix, recurrent, route, select,
)


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class TestReference(unittest.TestCase):
    def test_kda_chunk_and_single_steps(self):
        rng = torch.Generator().manual_seed(530)
        x = torch.randn(5, 3, 2, 128, generator=rng).bfloat16()
        window = torch.randn(3, 3, 2, 128, generator=rng).bfloat16()
        weight = torch.randn(3, 2, 128, 4, generator=rng).bfloat16()
        decay = torch.rand(5, 2, 128, generator=rng)
        beta = torch.rand(5, 2, generator=rng)
        state = torch.randn(2, 128, 128, generator=rng)
        before = state.clone()
        qkv, tail = causal_conv(x, window, weight)
        block_y, block_state = recurrent(qkv, decay, beta, state)
        exact(state, before)
        exact(tail, x[-3:])
        step_state = state
        for t in range(len(x)):
            step, window = causal_conv(x[t:t+1], window, weight)
            exact(step, qkv[t:t+1])
            y, step_state = recurrent(step, decay[t:t+1], beta[t:t+1], step_state)
            exact(y, block_y[t:t+1])
        exact(step_state, block_state)
        exact(window, tail)

    def test_kda_small_key_vk_layout(self):
        # A nonzero vector becomes unit length, zero vectors stay zero.
        x = torch.zeros(1, 3, 1, 128, dtype=BF)
        x[0, :2, 0, 3] = 2 ** -11
        x[0, 2, 0, 5] = 4
        state = torch.zeros(1, 128, 128)
        state[0, 5, 3], state[0, 3, 5] = 2, 8
        decay = torch.ones(1, 1, 128)
        decay[0, 0, 3], decay[0, 0, 5] = .5, .25
        output, updated = recurrent(x, decay, torch.tensor([[.25]]), state)
        expected = torch.zeros_like(state)
        expected[0, 3, 5] = 2
        expected[0, 5, 3] = 1 + (4 - 1) * .25
        exact(updated, expected)
        exact(output[0, 0], (expected[0, :, 3] * 128 ** -.5).bfloat16())
        x[:, :2].zero_()
        output, updated = recurrent(x, decay, torch.tensor([[.25]]), state)
        exact(updated, state * decay)
        exact(output, torch.zeros_like(output))

    def test_kpool_carry(self):
        k = torch.arange(9.).view(9, 1).expand(9, 128)
        ape = torch.arange(4.).view(4, 1).expand(4, 128)
        gate = -ape.repeat(3, 1)[:9]
        tail = torch.empty(0, 2, 128)
        for start, end in ((0, 3), (3, 4), (4, 9)):
            groups, tail = compress(k[start:end], gate[start:end], tail, ape)
            means = k[start//4*4:end//4*4].reshape(-1, 4, 128).mean(1)
            exact(groups, means.bfloat16())
            exact(tail, torch.stack((k[end//4*4:end], gate[end//4*4:end]), 1))

    def test_dsa_cutoff_and_causal_tail(self):
        query = torch.zeros(7, 32, 128, dtype=BF)
        query[:, 0, 0], query[:, 1, 0] = 1, 2
        weights = torch.zeros(7, 32, dtype=BF)
        weights[:, 0], weights[:, 1] = 1, -1
        weights[5].neg_()
        weights[6].zero_()  # all equal scores, keep lower pool IDs
        pools = torch.zeros(513, 128, dtype=BF)
        pools[0, 0], pools[-1, 0] = -1, 1
        indices = select(query, weights, pools, 2047)
        for t in range(4):
            self.assertEqual(indices[t].tolist(), list(range(2048 + t)) + [-1] * (3 - t))
        # Completing the 513th pool can exclude the current row itself.
        self.assertEqual(indices[4].tolist(), list(range(2048)) + [-1] * 3)
        self.assertEqual(indices[5].tolist(), list(range(4, 2053)) + [-1] * 2)
        self.assertEqual(indices[6].tolist(), list(range(2048)) + [2052, 2053, -1])
        self.assertEqual(old_positions([(2051, 1)], indices[4:5]), 2048)
        selected = select(query[5:6], weights[5:6], pools, 2051)
        self.assertEqual(old_positions([(2051, 1)], selected), 2047)

    def test_absorbed_mla(self):
        kv = torch.zeros(3, 512, dtype=BF)
        kv[:, 0] = torch.tensor([1, 2, 50])
        q = torch.zeros(2, 1, 512, dtype=BF)
        q[:, 0, 0] = 16
        y = attend(q, kv, torch.tensor([[0, -1], [0, 1]]))
        exact(y[0, 0], kv[0])
        # Scaling uses the original 256-wide query head.
        exact(y[1, 0, 0], (1 + torch.sigmoid(torch.tensor(1.))).bfloat16())

    def test_dynamic_quantization(self):
        x = torch.tensor([[127, .5, 1.5, -2.5], [-63.5, .5, -1, 1.5], [0, 0, 0, 0]], dtype=BF)
        q, scale = dynamic(x)
        exact(scale, torch.tensor([[1.], [.5], [1.]]))
        exact(q, torch.tensor([[127, 0, 2, -2], [-127, 1, -2, 3], [0, 0, 0, 0]], dtype=torch.int8))

    def test_row_parallel_int8(self):
        rng = torch.Generator().manual_seed(531)
        w = torch.randint(-128, 128, (16, 128), generator=rng, dtype=torch.int8)
        q = torch.randint(-127, 128, (3, 128), generator=rng, dtype=torch.int8)
        q[:, ::32] = 127
        scale = torch.arange(1., 17) / 64
        factor = torch.tensor([.25, .5, 1., 2.])
        x = q.float() * factor.repeat_interleave(32)
        prefix = BASE + "layers.0.proj."
        layer = Layer(0, {prefix+"weight": w, prefix+"weight_scale": scale}, Trace())
        y = layer.quantized("proj", x.bfloat16(), row_parallel=True)
        expected = torch.zeros_like(y, dtype=torch.float32)
        for a, b, f in zip(q.chunk(4, 1), w.chunk(4, 1), factor):
            acc = a.int() @ b.int().T
            expected += (acc.float() * scale * f).bfloat16().float()
        exact(y, expected.bfloat16())

    def test_mhc_pre_and_deferred_post(self):
        x = torch.zeros(1, 4, 4096, dtype=BF)
        x[0, 0, ::2], x[0, 1, 1::2] = 1, 2
        fn, base = torch.zeros(24, 16384), torch.zeros(24)
        fn[:8, 0] = torch.arange(-4., 4)
        base[8:] = torch.tensor([5., 1., 2., 0.] + [0.] * 12)
        y, post, comb = pre_mix(x, fn, torch.tensor([.5, 2., 1.]), base, torch.ones(4096))
        mix = fn[:8, 0] * torch.rsqrt(torch.tensor(5/8 + 1e-5))
        exact(post[0, :, 0], 2 * (2 * mix[4:]).sigmoid())
        a, b = ((.5 * mix[:2]).sigmoid() + 1e-6)
        values = torch.stack([a, 2*b]).bfloat16().float().repeat(2048)
        exact(y[0], (values * torch.rsqrt(values.square().mean() + 1e-5)).bfloat16())
        matrix = base[8:].view(4, 4).softmax(1) + 1e-6
        for step in range(39):
            matrix = matrix / (matrix.sum(step % 2, keepdim=True) + 1e-6)
        exact(comb[0], matrix)
        expected = y.float()[:, None] * post
        expected[0, :, ::2] += matrix[0, :, None]
        expected[0, :, 1::2] += 2 * matrix[1, :, None]
        exact(post_mix(Boundary(y, x, post, comb)), expected.bfloat16())

    def test_router_bias_and_reuse(self):
        x = torch.ones(2, 1, dtype=BF)
        gate, bias = torch.zeros(288, 1, dtype=BF), torch.zeros(288)
        gate[70], gate[73] = -1, 2
        bias[70], bias[73] = 1, -1
        ids, probabilities, _ = route(x, gate, bias)
        self.assertEqual(ids.tolist(), [[70, 0, 1, 2, 3, 4, 5, 6]] * 2)
        self.assertEqual(layer_load(ids), ((8, 16), (0, 0), (0, 0), (0, 0)))
        scores = torch.tensor([-1.] + [0.] * 7).sigmoid()
        exact(probabilities, (2.5 * (scores / scores.sum())).repeat(2, 1))
        prefix = BASE + "layers.3.mlp.gate."
        layer = Layer(3, {prefix+"weight": gate, prefix+"e_score_correction_bias": bias}, Trace())
        visited = []

        def expert(name, rows, tp):
            self.assertEqual(rows.shape, (2, 1))
            if name == "mlp.shared_experts":
                self.assertTrue(tp)
                return torch.full_like(rows, 2.)
            self.assertFalse(tp)
            visited.append(int(name.split(".")[-1]))
            return torch.full_like(rows, float(visited[-1]))

        layer.mlp = expert
        y = layer.ffn(x)
        self.assertEqual(visited, [0, 1, 2, 3, 4, 5, 6, 70])
        exact(y, (2 + (probabilities * ids).sum(1, keepdim=True)).bfloat16())
