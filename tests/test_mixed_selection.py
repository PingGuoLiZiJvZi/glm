"""Small CPU-only fixtures for mixed and carried PP0 Top-512 decisions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from glm_mega import mixed_selection as audit
from glm_mega.check_dsa import _combined, _select
from glm_mega.protocol import Batch, Request
from glm_mega.reference import select, state_key
from glm_mega.snapshot import describe, write


class Data(dict):
    def __init__(self, batch, **meta):
        super().__init__()
        self.batch, self.meta, self.desc = batch, dict(events={}, **meta), {}

    def save(self, name, value, event=None):
        self[name] = value
        self.desc[name] = describe(value)
        if event:
            self.meta["events"][event] = self.desc[name]

    def pools(self, slot, value=0):
        req = self.batch.requests[slot]
        fields = {"pools":torch.full((req.end//4, 128), value, dtype=torch.bfloat16),
                  "tail":torch.full((req.end%4, 2, 128), value, dtype=torch.float32)}
        if "source" in self.meta:
            for field, x in fields.items():
                for rank in range(4):
                    key = f"{rank}.3.{field}.{slot}"
                    self.save(key, x, key)
        else:
            base = "state."+state_key(req, 3)
            self.save(base+"position", torch.tensor([req.end], dtype=torch.int32))
            for field, x in fields.items():
                self.save(base+field, x)


@patch.object(audit, "LAYERS", (3,))
class MixedTest(unittest.TestCase):
    def test_two_in_flight(self):
        earlier = Batch(0, (Request(7,1,0,5,False,True),))
        left, right = Data(earlier), Data(earlier, source={})
        left.pools(0, 1)
        right.pools(0, 2)
        batch = Batch(2, (Request(7,1,5,1,True,False),))
        cpu, ordered = Data(batch, config={}), Data(batch, source={}, prefix={})
        with patch.object(audit, "_pair", return_value=(left,right)) as read:
            a,b = audit.histories(Path("G3"),cpu,ordered)[0,3]
            read.assert_called_once_with(Path("G3"),0,{})
            self.assertTrue((a[1] == 1).all() and (b[1] == 2).all())
            ordered.meta["resumed_from"] = "ordered-1.safetensors"
            with self.assertRaisesRegex(ValueError,"predecessor"):
                audit.histories(Path("G3"),cpu,ordered)

    def test_m129_two_fresh_owners_and_decode(self):
        reqs = [Request(i, 1, 4096, 1, True, False) for i in range(32)]
        reqs += [Request(32, 1, 0, 17, False, True), Request(33, 1, 0, 80, False, False)]
        batch = Batch(32, tuple(reqs))
        cpu, ordered = Data(batch), Data(batch, source={})
        state, rows = {}, []
        for j, req in enumerate(reqs):
            cpu.pools(j)
            ordered.pools(j)
            if req.decode:
                initial = torch.zeros(1024, 128, dtype=torch.bfloat16), torch.empty(0, 2, 128)
                state[j, 3] = initial, initial
                a = torch.full((1, 2051), -1, dtype=torch.int32)
                a[0, :2048] = torch.arange(2048)
                a[0, 2048] = 4096
            else:
                pos = torch.arange(req.length, dtype=torch.int32)
                a = torch.where(pos <= pos[:, None], pos, -1)
            key = "3."+state_key(req, 3)+"selected"
            cpu.save("trace."+key, a, key)
            rows.append(F.pad(a, (0, 2056-a.size(1)), value=-1))

        def save(x):
            for r in range(4):
                ordered.save("3.selected", x, f"{r}.3.selected")

        b = torch.cat(rows)
        b[31, :2048] += 4
        save(b)
        changed = audit.changes(cpu, ordered, state)
        self.assertEqual(list(changed[3]), [31])
        self.assertEqual(changed[3][31][0], 31)
        b[49, 0] = 1  # second fresh owner must start from logical position 0
        save(b)
        with self.assertRaisesRegex(ValueError, "invalid masked selection"):
            audit.changes(cpu, ordered, state)

    def test_nonzero_history_cut_and_tie(self):
        req = Request(63, 1, 2049, 5, False, False, 2049)
        iq = torch.ones(5, 32, 128, dtype=torch.bfloat16)
        iw = torch.ones(5, 32, dtype=torch.bfloat16)
        inputs = (None, iq.flatten(1), iw)
        keys = torch.zeros(513, 128, dtype=torch.bfloat16)
        tied = keys.clone()
        keys[-1] = 1
        cpu = select(iq, iw/64, keys, req.history)
        ordered = _select(_combined(iq, iw), tied, req.history)
        rows = torch.tensor([2, 3, 4])
        change = 7, rows, cpu[rows, :2048:4]//4, ordered[rows, :2048:4]//4
        with patch.object(audit, "emit") as emit:
            result = audit.rank({}, req, change, (inputs, keys), (inputs, tied), False)
            self.assertEqual(result["fp64_cross"], 3)
            self.assertEqual(result["tied_rows"]["ordered.ordered"], 3)
            first = emit.call_args_list[0].kwargs
            self.assertEqual((first["row"], first["position"]), (9, 2051))
            self.assertEqual(first["cuts"]["ordered.ordered"]["ids"], [511, 512])
            change[-1][0, -1] = 512
            with self.assertRaisesRegex(ValueError, "ordered Top-512 mismatch"):
                audit.rank({}, req, change, (inputs, keys), (inputs, tied), False)

    def test_carried_slot_changes_and_missing_ordered_tail(self):
        # Prompt moves from slot 1 to slot 0 after decode completion.
        prev = Batch(4, (Request(5, 1, 4096, 1, True, False),
                         Request(63, 3, 0, 8129, False, False)))
        now = Batch(5, (Request(63, 3, 8129, 4, False, False, 8129),))
        cpu, ordered = Data(now, config={}), Data(now, source={}, prefix={})
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for file, meta, value in [("4", {"config":{}}, 1), ("ordered-4", {"source":{}}, 2)]:
                previous = Data(prev, **meta)
                previous.pools(1, value)
                # Safetensors requires independent storage per rank.
                tensors = {k:x.clone() for k,x in previous.items()}
                tensors["input"] = torch.arange(prev.n, dtype=torch.int32)
                write(root/f"{file}.safetensors", prev, tensors, **previous.meta)
            left, right = audit.histories(root, cpu, ordered)[0, 3]
            self.assertEqual((left[1][0, 0, 0].item(), right[1][0, 0, 0].item()), (1, 2))
            self.assertEqual((left[0][0, 0].item(), right[0][0, 0].item()), (1, 2))
            (root/"ordered-4.safetensors").unlink()
            with self.assertRaises(FileNotFoundError):
                audit.histories(root, cpu, ordered)

    def test_rebuild_finishes_partial_pool_with_own_tail(self):
        batch = Batch(8, (Request(0, 1, 4096, 1, True, False),
                          Request(63, 1, 3, 1, False, False, 3)))
        cpu, ordered = Data(batch), Data(batch, source={})
        cpu.pools(1, 4)
        ordered.pools(1, 7)
        # Each projection sees both rows. Only the second (zero gate) is
        # appended to the three committed keys from the previous cut.
        x = torch.zeros(2, 128, dtype=torch.bfloat16)
        x[0] = 1
        ordered.meta["events"] = dict(ordered.meta["events"],
                                       **{"0.3.ik":describe(x), "0.3.ig":describe(x)})

        class Weights:
            def get(self, name, *, runtime):
                return {"wk.weight":torch.eye(128), "index_kpool_compress_gate":torch.eye(128),
                        "k_norm.weight":torch.zeros(128), "k_norm.bias":torch.ones(128),
                        "index_kpool_compress_ape":torch.zeros(4, 128)}[name.split("indexer.")[1]]

        def prior(value):
            tail = torch.zeros(3, 2, 128)
            tail[:, 0] = value
            return torch.empty(0, 128, dtype=x.dtype), tail

        cache = {(1, 3):(prior(5), prior(9))}
        args = {3:(x,x,x)}, cache, {3:{1:(1,)}}
        audit.rebuild(Weights(), cpu, *args, ordered=False)
        with patch.multiple(audit, linear=audit.reference.project, exp=torch.exp,
                            sqrt=torch.sqrt, div=torch.div):
            audit.rebuild(Weights(), ordered, *args, ordered=True)
            cache[1, 3] = prior(5), prior(5)
            with self.assertRaisesRegex(ValueError, "pools slot 1"):
                audit.rebuild(Weights(), ordered, *args, ordered=True)
