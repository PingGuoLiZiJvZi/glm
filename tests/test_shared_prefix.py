"""Small, CPU-only fixtures. No checkpoint, model, or persistent run directory."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from glm_mega import shared_prefix as shared
from glm_mega.inputs import Prompt, schedule
from glm_mega.protocol import Batch, Feedback
from glm_mega.reference import state_key
from glm_mega.snapshot import read, write


class SharedPrefixTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = {"threads":12, "seed":5300}
        self.prompts = [Prompt("bench", i, "", (i, i+1, i+2)) for i in range(64)]
        self.frozen = {n:schedule(n, shared._SHAPES[n], self.prompts)
                       for n in ("D64", "D2", "M128")}
        self.calls = []
        for mock in (patch.object(shared, "Weights"),
                     patch.object(shared, "load", return_value=(self.prompts, self.frozen)),
                     patch.object(shared.oracle, "version", return_value=self.config),
                     patch.object(shared.oracle, "step", side_effect=self.step),
                     patch.object(shared, "_layout", return_value={"tiny": ((1,), torch.float32)})):
            mock.start()
            self.addCleanup(mock.stop)
        requests, tokens = next(shared.oracle.prefill_chunks(self.prompts, self.frozen["D2"]))
        self.original = self.root/"D1/0.safetensors"
        self.batch = Batch(0, requests)
        self.ids = torch.tensor(tokens, dtype=torch.int32)
        self.save(self.batch, self.ids, self.original, self.config)

    def save(self, batch, ids, path, config, bad_position=False):
        req, = batch.requests
        fb = Feedback.from_samples(batch, [])
        ctrl, sample = fb.pack()
        data = dict(input=ids, control=torch.tensor(list(ctrl), dtype=torch.uint8),
                    samples=torch.tensor(list(sample), dtype=torch.uint8))
        for layer in range(45):
            key = "state."+state_key(req, layer)
            pos = req.end + int(bad_position and layer == 44)
            data[key+"position"] = torch.tensor([pos], dtype=torch.int32)
            data[key+"tiny"] = torch.tensor([float(req.request_id)])
        write(path, batch, data, config=config, feedback=asdict(fb))

    def step(self, weights, batch, ids, state, path, config):
        self.calls.append((batch.mode, batch.batch_id))
        if batch.mode == "prefill":
            self.assertFalse(state)
            self.save(batch, ids, path, config)
            return
        self.assertEqual(len(state), batch.batch_id*45*2)
        for req in batch.requests:
            if req.history:
                key = state_key(req, 44)
                self.assertEqual(state[key+"position"].item(), req.history)
                self.assertEqual(state[key+"tiny"].item(), req.request_id)
        state.clear()
        write(path, batch, {"input":ids}, config=config)

    def test_share_between_cases(self):
        shared.generate(self.root, shared.indices("1,2-31"), ["D2", "M128"])
        self.assertEqual(self.calls, [("prefill",i) for i in range(1,32)] +
                         [("decode",2), ("mixed",32)])
        for name, i in (("D2",2), ("M128",32)):
            directory = self.root/name
            self.assertTrue((directory/"0.safetensors").samefile(self.original))
            self.assertTrue((directory/"1.safetensors").samefile(self.root/"prefix-4096/1.safetensors"))
            before = list(shared.oracle.prefill_chunks(self.prompts, self.frozen[name]))
            batch, data, info = read(directory/f"{i}.safetensors")
            self.assertEqual(batch, Batch(i, before[-1][0]))
            self.assertEqual(data["input"].tolist(), before[-1][1])
            self.assertEqual(info["config"], self.config)
        with self.assertRaises(FileExistsError):
            shared.generate(self.root, [], ["D2"])

    def test_missing_reused_and_conflicting(self):
        with self.assertRaises(FileNotFoundError):
            shared.generate(self.root, [], ["D2"])
        shared.generate(self.root, [1], [])
        shared.generate(self.root, [1], [])
        self.assertEqual(self.calls, [("prefill",1)])
        path = self.root/"D2/1.safetensors"
        path.parent.mkdir()
        path.write_bytes(b"conflict")
        with self.assertRaises(FileExistsError):
            shared.generate(self.root, [], ["D2"])
        self.assertEqual(path.read_bytes(), b"conflict")

    def test_reject_mismatch_before_running(self):
        for changes, reason in (({"ids":self.ids.flip(0)}, "input"),
                                ({"config":{}}, "configuration"),
                                ({"bad_position":True}, "position"),
                                ({"batch":Batch(1, self.batch.requests)}, "batch")):
            args = dict(batch=self.batch, ids=self.ids, path=self.original, config=self.config)
            self.save(**(args | changes))
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                shared.generate(self.root, [1], [])
        self.frozen["D2"][1]["digest"] = "changed"
        with self.assertRaisesRegex(ValueError, "digest"):
            shared.generate(self.root, [1], ["D2"])
        self.assertFalse(self.calls)

    def test_indices(self):
        self.assertEqual(shared.indices("0-1,5,63"), [0,1,5,63])
        for bad in ("-1", "64", "0-2,2", "3-1", "", "2-", "1,2,"):
            with self.subTest(bad), self.assertRaises(ValueError):
                shared.indices(bad)

    @unittest.skipUnless(Path("build/libglm_int_mm.so").is_file(), "build CPU SDOT first")
    def test_sdot_cli(self):
        digest = sha256(Path("build/libglm_int_mm.so").read_bytes()).hexdigest()
        config = dict(self.config, integer_backend="sdot", integer_library=digest)
        self.save(self.batch, self.ids, self.original, config)

        def with_dot(*args):
            x = torch.ones((8,16), dtype=torch.int8)
            self.assertTrue((torch._int_mm(x, x.T) == 16).all())
            self.step(*args)

        with patch.object(shared.oracle, "step", side_effect=with_dot), \
                patch("sys.argv", ["shared_prefix", "--root", str(self.root),
                                   "--sdot", "--indices", "0-1", "--cases", "D2"]):
            shared.main()
        self.assertEqual(self.calls, [("prefill",1), ("decode",2)])
        self.assertEqual(read(self.root/"D2/2.safetensors")[2]["config"], config)
