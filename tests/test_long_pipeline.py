"""A small causal recurrence checks the scheduling and snapshot contract."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from glm_mega import long_pipeline as lp
from glm_mega.protocol import Batch, Boundary, Feedback, Request
from glm_mega.reference import Trace, state_key
from glm_mega.snapshot import read


class TestLongPipeline(unittest.TestCase):
    def test_temporal_state_and_shared_boundary(self):
        cpus = sorted(os.sched_getaffinity(0))
        if len(cpus)<4:
            self.skipTest("four CPU cores required for the pipeline fixture")

        def fake(weights,batch,value,state,trace,first=0,stop=24):
            r, = batch.requests
            x = int(value[0]) if not first else int(value.hidden[0,0])
            changes = {}
            for layer in range(first,stop):
                key = state_key(r,layer)
                self.assertEqual(state[key+"position"].item(),r.history)
                x = (3*x+state[key+"acc"].item()+layer)%173
                changes[key+"acc"] = torch.tensor([x])
                changes[key+"position"] = torch.tensor([r.end])
                trace.record(layer,"gate.ids",changes[key+"acc"])
            hidden = torch.full((1,4096),x,dtype=torch.bfloat16)
            if stop==45:
                return (hidden,torch.empty(0,16),Feedback.from_samples(batch,[])),changes
            return Boundary(hidden,hidden[:,None,:].repeat(1,4,1),torch.ones(1,4,1),torch.ones(1,4,4)),changes

        with (tempfile.TemporaryDirectory() as directory, patch.object(lp,"run",fake),
              patch.object(lp.oracle,"run",fake), patch.object(lp,"DotProduct") as backend,
              patch.object(Trace,"budget",return_value={"n":1,"batch_ms":0.1})):
            backend.return_value.__enter__.return_value.calls=1
            jobs = []
            for i in range(1,7):
                b = Batch(i,(Request(0,1,i,1,False,False,i),))
                jobs.append((Path(directory)/str(i),b,torch.tensor([i+1],dtype=torch.int32)))
            config={"threads":1}
            state = {f"0.1.{i}.{key}":torch.tensor([v])
                     for i in range(45) for key,v in (("acc",i),("position",1))}
            lp.pipeline(None,jobs,state.copy(),config,cpus[:4])
            for path,batch,ids in jobs:
                other = path.with_suffix(".serial")
                lp.oracle.step(None,batch,ids,state,other,config)
                expected,_,manifest = read(other)
                actual,_,meta = read(path)
                self.assertEqual(actual,expected)
                self.assertEqual(meta,manifest)
            with self.assertRaisesRegex(ValueError,"stale recurrence"):
                lp.Block(*jobs[0]).advance(None,state,0,12,config)
