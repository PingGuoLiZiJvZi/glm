"""Build just the host tensor check. No Ascend runtime or device is needed."""
import ctypes as c
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import torch

from glm_mega.verify_front import _checker, pending_snapshots
from glm_mega.protocol import Batch, Request
from glm_mega.snapshot import read


class HostCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with TemporaryDirectory() as tmp:
            lib = Path(tmp)/"check.so"
            subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared",
                            "device/host_check.cpp", "-o", str(lib)], check=True)
            cls.check = staticmethod(_checker(c.CDLL(str(lib))))

    def test_unaligned_and_short(self):
        for dtype in (torch.float32,torch.bfloat16):
            for size in (0,1,7,8,16,17,4099):
                x = torch.full((size+1,),torch.finfo(dtype).max,dtype=dtype)[1:]
                self.check(0,1,"state",x,x.clone())
                if size:
                    y = x.clone()
                    y[-1] = -y[-1]
                    with self.assertRaisesRegex(ValueError,"index="):
                        self.check(0,1,"state",x,y)

    def test_nonfinite_and_zero_sign(self):
        for dtype in (torch.float32,torch.bfloat16):
            for index in (0,7,16):
                for bad in (float("inf"),float("-inf"),float("nan")):
                    x = torch.zeros(17,dtype=dtype)
                    x[index] = bad
                    with self.assertRaisesRegex(ValueError,"non-finite"):
                        self.check(0,1,"state",x,x.clone())
                x = torch.zeros(17,dtype=dtype)
                y = x.clone()
                y[index] = -0.
                with self.assertRaisesRegex(ValueError,"index="):
                    self.check(0,1,"state",x,y)


class SnapshotQueue(unittest.TestCase):
    def test_repeated_output_keeps_last_published_batch(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"pp0-1.safetensors"
            request = Request(2, 1, 32, 1, True, False)
            with pending_snapshots() as pending:
                for i in (1, 2):
                    batch = Batch(i, (request,))
                    pending.append((path, batch, {"x":torch.tensor([i])}, {"reference":"d1"}))
                self.assertFalse(path.exists())
            saved, values, metadata = read(path)
            self.assertEqual(saved, batch)
            self.assertEqual(values["x"].item(), 2)
            self.assertEqual(metadata["reference"], "d1")

    def test_snapshot_error_is_reported(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"bad.safetensors"
            with self.assertRaisesRegex(ValueError, "non-finite"):
                with pending_snapshots() as pending:
                    pending.append((path, None, {"x":torch.tensor([float("nan")])}, {}))
            self.assertFalse(path.exists())
