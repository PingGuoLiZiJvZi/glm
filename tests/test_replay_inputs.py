"""Independent cases can share a verified prefix inode without sharing slots."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory
import unittest
import torch

from glm_mega.protocol import Batch, Request
from glm_mega.replay_inputs import ReplayInputs, case_steps
from glm_mega.snapshot import read, write


class ReplayInputsTest(unittest.TestCase):
    def test_share_only_verified_reference_values(self):
        with TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as readers:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            batch = Batch(0, (Request(0,1,0,1,False,True),))
            kv = torch.zeros(1024,512,dtype=torch.bfloat16)
            other = kv.clone()
            other[-1,0] = 1
            key, replica = "0.3.kv.0", "1.3.kv.0"
            write(a,batch,{key:kv,replica:kv.clone()})
            write(b,batch,{key:kv,replica:other})
            pool = {}
            _, first, _ = read(a,readers=readers,reference_kv=pool)
            _, second, _ = read(b,readers=readers,reference_kv=pool)
            self.assertIs(first[key], first[replica])
            self.assertIs(first[key], second[key])
            self.assertTrue(torch.equal(second[replica], other))
            self.assertEqual(len(pool), 2)
            # A failed asynchronous read must not seed another case.
            with b.open("r+b") as stream:
                stream.seek(-1,2)
                stream.write(b"\xff")
            failed = {}
            with self.assertRaisesRegex(ValueError, "corrupt tensor"):
                read(b,readers=readers,reference_kv=failed)
            self.assertFalse(failed)

    def test_sources_and_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root/"P128",root/"P256"
            b.mkdir()
            batch = Batch(0, (Request(0,1,0,1,False,True),))
            x = torch.tensor([7])
            write(a/"0.safetensors",batch,dict(input=x,control=x.clone(),samples=x.clone()),config={})
            write(a/"ordered-0.safetensors",batch,dict(input=x),source={})
            for path in a.iterdir():
                (b/path.name).hardlink_to(path)
            inputs = ReplayInputs(root,["P128","P256"])
            self.assertEqual(inputs.unique_files,2)
            inputs.check_files(b)
            write(b/"ordered-0.safetensors",batch,dict(input=x),source={})
            inputs.check_files(a)
            with self.assertRaisesRegex(ValueError,"replaced"):
                inputs.check_files(b)

    def test_continuations_and_history(self):
        root = Path("/runs")
        for case, steps in (("D1",(1,2)),("C8192",(0,1)),("G1-M129",(32,)),
                            ("G2",(63,64,65)),("D12",(12,)),("M8192",(32,))):
            self.assertEqual(case_steps(root,case), steps)
