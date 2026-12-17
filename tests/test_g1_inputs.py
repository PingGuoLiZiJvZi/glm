"""CPU-only G1 cut, owner and prefix reuse checks without model execution."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from glm_mega import g1_inputs as g1
from glm_mega.inputs import Prompt, schedule
from glm_mega.protocol import Request


class G1InputsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompts = [Prompt("bench", i, "", (10*i, 10*i+1, 10*i+2)) for i in range(64)]
        self.frozen = {name: schedule(name, g1._SHAPES[name], self.prompts)
                       for name in ("D64", "M8192")}
        loader = patch.object(g1, "load", return_value=(self.prompts, self.frozen))
        loader.start()
        self.addCleanup(loader.stop)

    def test_rows_graphs_tokens_and_samples(self):
        for n, graph in [(3, 4), (9, 12), (17, 24), (33, 48), (63, 64),
                         (65, 128), (127, 128), (129, 256), (8191, 8192)]:
            with self.subTest(n=n):
                count = n if n < 64 else 32
                name = f"G1-D{n}" if n < 64 else f"G1-M{n}"
                batch, ids = g1.plan(self.prompts, self.frozen, name)
                self.assertEqual((batch.batch_id, batch.n, batch.graph), (count, n, graph))
                self.assertEqual(batch.mask, (True,)*n + (False,)*(graph-n))
                self.assertEqual(batch.requests[:count],
                                 tuple(Request(i, 1, 4096, 1, True, False) for i in range(count)))
                expected = [self.prompts[i].tokens(4097)[4096] for i in range(count)]
                samples = list(range(count))
                queues = {}
                if n == 129:
                    self.assertEqual(batch.requests[32:], (Request(32, 1, 0, 17, False, True),
                                                           Request(33, 1, 0, 80, False, False)))
                    queues = {(32, 1): self.prompts[32].tokens(17),
                              (33, 1): self.prompts[33].tokens(81)}
                    expected.extend(queues[32, 1] + queues[33, 1][:80])
                    samples.append(48)
                elif n > 64:
                    queues = {(32, 1): self.prompts[32].tokens(8193)}
                    expected.extend(queues[32, 1][:n-32])
                self.assertEqual(g1.prefill_tokens(self.root, name), queues)
                self.assertEqual(batch.sample_rows, tuple(samples))
                self.assertEqual(ids.dtype, torch.int32)
                self.assertEqual(ids.tolist(), expected)

    def test_shared_once_and_no_overwrite(self):
        for i in range(9):
            path = self.root/("prefix-4096" if i else "D1")/f"{i}.safetensors"
            path.parent.mkdir(exist_ok=True)
            path.touch()

        def read(path, batch, ids, config):
            i = batch.batch_id
            self.assertEqual(batch.requests, (Request(i, 1, 0, 4096, False, False),))
            self.assertEqual(ids.tolist(), list(self.prompts[i].tokens(4096)))
            return {i: "initial"}

        def step(weights, batch, ids, state, path, config):
            self.assertEqual(state, dict.fromkeys(range(batch.n), "initial"))
            state.clear()
            path.write_bytes(b"finished")

        with patch.object(g1, "Weights"), patch.object(g1.oracle, "version", return_value={}), \
                patch.object(g1, "_read_prefix", side_effect=read) as check, \
                patch.object(g1.oracle, "step", side_effect=step) as run:
            g1.generate(self.root, ["G1-D9", "G1-D3"])
            self.assertEqual(check.call_count, 9)
            self.assertTrue((self.root/"G1-D9/0.safetensors").samefile(self.root/"D1/0.safetensors"))
            self.assertTrue((self.root/"G1-D3/2.safetensors").samefile(self.root/"G1-D9/2.safetensors"))
            with self.assertRaises(FileExistsError):
                g1.generate(self.root, ["G1-D3"])
            with self.assertRaises(FileNotFoundError):
                g1.generate(self.root, ["G1-D17"])
            self.assertEqual(run.call_count, 2)

    def test_reject_changed_schedule_or_unknown_case(self):
        with self.assertRaises(ValueError):
            g1.step_id("G1-M128")
        self.frozen["M8192"][-1]["digest"] = "changed"
        with self.assertRaisesRegex(ValueError, "M8192"):
            g1.prefill_tokens(self.root, "G1-M65")
        self.frozen["D64"][1]["history"] -= 1
        with self.assertRaisesRegex(ValueError, "D64"):
            g1.plan(self.prompts, self.frozen, "G1-D3")
