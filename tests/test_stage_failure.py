"""Keep recoverable evidence when a resident command fails."""
from contextlib import contextmanager, ExitStack
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from glm_mega import stage, runtime
from glm_mega.resident import Session


class Failure(TestCase):
    def test_stale_slot_tail_and_no_ack(self):
        session=Session.__new__(Session)
        session.seq,session.acknowledged,session.ring,session.length=6,5,4,8
        session.done,session.status,session.trace=1000,2000,3000
        session.p=SimpleNamespace(graph_labels={48:["a","b","c","d"]},
                                  exchange=SimpleNamespace(control=[0,0,0,4000]))
        reads={1128:[2]*8,2128:[1,48,48]+[0]*10+[6,0,0],3064:[200,8,48,215,216,111,113,114],
               4000:[41,1]+[0]*30+[2]+[0]*31}
        session.dev=SimpleNamespace(rank=3,get=lambda ptr,n,t:torch.tensor(reads[ptr],dtype=t).view(n))
        info=session.progress()
        self.assertEqual((info["graph"],info["observed"],info["last"],info["next"]),(48,2,"b","c"))
        self.assertEqual(info["tp_epoch_error"],[[41,1],[2,0]])
        reads[2128][13]=2
        self.assertNotIn("observed",session.progress())
        self.assertEqual(session.acknowledged,5)

    def test_write_before_device_exit(self):
        with TemporaryDirectory() as folder, ExitStack() as stack:
            @contextmanager
            def devices():
                try:
                    yield []
                finally:
                    dst,=Path(folder).glob("pp0-*.json")
                    record=json.loads(dst.read_text())
                    self.assertEqual(record["reports"],[{"batch_id":0}])
                    self.assertIn("rank 3",record["failure"])
            stack.enter_context(patch.object(runtime,"devices",devices))
            stack.enter_context(patch.object(stage,"Weights"))
            stack.enter_context(patch.object(stage,"ReplayInputs",return_value=SimpleNamespace(
                cases=[(Path("D48"),[48])],unique_files=1)))
            stack.enter_context(patch.object(stage,"attach_baseline"))
            stack.enter_context(patch.object(Path,"read_bytes",return_value=b"lib"))
            stack.enter_context(patch.object(sys,"argv",["stage","--root",folder]))
            stack.enter_context(patch.dict(os.environ,GLM_UID=str(os.getuid()),GLM_GID=str(os.getgid())))
            instance=stack.enter_context(patch.object(stage,"Stage")).return_value
            instance.configure_mock(load=2,startup=1,memory=[],reports=[{"batch_id":0}],sessions=[])
            instance.run_case.side_effect=TimeoutError("rank 3")
            with self.assertRaises(TimeoutError):
                stage.main()
