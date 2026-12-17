"""CPU tests against the read-only model. No device or duplicate checkpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from glm_mega.weights import (
    EMBED, HEAD, KDA_STATE, NORM, PREFIX, Weights, _verify_channel_params, capacity,
)


class WeightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = Weights()

    def test_inventory(self):
        self.assertEqual(self.w.quantized, 36467)
        self.assertEqual(self.w.dtypes, {"BF16": 1025, "I8": 36467, "F32": 72976})
        for key in ("rot.weight", PREFIX + "layers.45.input_layernorm.weight"):
            with self.assertRaises(KeyError):
                self.w[key]
        self.assertEqual(self.w[EMBED].shape, (154880, 4096))
        self.assertNotEqual(self.w[EMBED].data_ptr(), self.w[HEAD].data_ptr())
        self.assertEqual(self.w[NORM].shape, (4096,))

    def test_partition(self):
        for name, axis in [(HEAD, 0), (PREFIX + "layers.0.self_attn.k_proj.weight", 0),
                           (PREFIX + "layers.0.mlp.down_proj.weight", 1),
                           (PREFIX + "layers.3.self_attn.q_b_proj.weight_scale", 0),
                           (PREFIX + "layers.3.self_attn.o_proj.weight", 1),
                           (PREFIX + "layers.3.mlp.shared_experts.gate_proj.weight", 0)]:
            for rank, expected in enumerate(self.w[name].chunk(4, axis)):
                actual = self.w.get(name, rank)
                self.assertEqual(actual.shape, expected.shape)
                self.assertEqual(actual.stride(), expected.stride())
                self.assertEqual(actual.data_ptr(), expected.data_ptr())
        for rank in range(4):
            layer = self.w.layer(4, rank, runtime=True)
            self.assertEqual(layer["attn_hc.fn"].dtype, torch.float32)
            self.assertEqual(layer["self_attn.g_a_proj.weight"].shape, (128, 4096))
            self.assertEqual(layer["self_attn.g_b_proj.weight"].shape, (2048, 128))
            self.assertEqual(layer["mlp.shared_experts.down_proj.weight_scale"].shape, (4096, 1))
            self.assertFalse(any(k.endswith("_offset") for k in layer))
            routed = {int(k.split(".")[2]) for k in layer if k.startswith("mlp.experts.")}
            self.assertEqual(routed, set(range(rank * 72, (rank + 1) * 72)))
            for e in routed:
                self.assertEqual(layer[f"mlp.experts.{e}.down_proj.weight"].shape, (4096, 2048))
        with self.assertRaises(ValueError):
            self.w.get(PREFIX + "layers.3.mlp.experts.72.down_proj.weight", 0)

    def test_capacity(self):
        self.assertEqual(KDA_STATE, 1085440)
        for stage, gib in enumerate((6.375, 5.3125)):
            ledger = capacity(self.w, stage, 3, [2**20])
            parts = ledger["bytes"]
            self.assertEqual(parts["experts"], 21 * 72 * 25198592)
            self.assertEqual(parts["kv"] + parts["index_pool"], int(gib * 2**30))
            self.assertIsNone(ledger["admitted"])
        extra = dict(graph_bytes=512, slot_bytes=4096, workspace_bytes=8192)
        full = [4097] * 128
        cap = capacity(self.w, 0, 1, full, **extra)["total_bytes"]
        for delta, fits in [(0, True), (-1, False)]:
            self.assertIs(capacity(self.w, 0, 1, full, available_bytes=cap + delta,
                                   **extra)["admitted"], fits)
        with self.assertRaises(ValueError):
            capacity(self.w, 1, 3, [2**20 + 1])

    def test_incomplete_and_invalid(self):
        with TemporaryDirectory() as root:
            Path(root, "shard.safetensors.part").touch()
            with self.assertRaisesRegex(ValueError, "unfinished"):
                Weights(root)
        for s, o in [(0., 0.), (float("inf"), 0.), (float("nan"), 0.), (1., -1.)]:
            with self.assertRaises(ValueError):
                _verify_channel_params("weight", torch.tensor([s]), torch.tensor([o]))
