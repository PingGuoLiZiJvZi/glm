from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from glm_mega.protocol import Batch, Request
from glm_mega.check_dsa import _combined, _select
from glm_mega.reference import select, state_key
from glm_mega.select_audit import (Snapshot, changes, cpu_combined, cpu_queries, cut, ordered_queries,
                                   prefix, prompt_changes, prompt_rank, prompt_scores)
from glm_mega.snapshot import describe, write


class SelectAuditTest(unittest.TestCase):
    def test_prompt_scores_keep_prefix_length_and_ties(self):
        gen = torch.Generator().manual_seed(512)
        first, n = 2051, 2060
        rows = torch.arange(first, n)
        iq = torch.randn(n, 4096, generator=gen).bfloat16()
        iw = torch.randn(n, 32, generator=gen).bfloat16()
        pools = torch.randn(n//4, 128, generator=gen).bfloat16()
        inputs = (None, iq, iw)
        scores = prompt_scores(inputs, pools, rows, cpu_combined(inputs))
        q, w = iq[rows].view(-1, 32, 128), iw[rows]
        cpu = select(q, w/64, pools, first)
        ordered = _select(_combined(q, w), pools, first)
        for side, expected in (("cpu", cpu), ("ordered", ordered)):
            ids, _, _, _ = cut(scores[side])
            self.assertTrue(torch.equal(ids, expected[:, :2048:4]//4))
        self.assertTrue(torch.isneginf(scores["cpu"][0, 513:]).all())
        # Exact ties at the cutoff favour pool 511 over 512.
        tied = torch.zeros_like(pools)
        u = cpu[:, :2048:4]//4
        v = torch.arange(512)[None].expand_as(u)
        changed = (u != v).any(1)
        self.assertTrue(changed.any())
        data = rows[changed], u[changed], v[changed]
        with patch("glm_mega.select_audit.emit"):
            result = prompt_rank("test", 3, data, (inputs, pools), (inputs, tied), False)
            self.assertEqual(result["tied_rows"]["ordered.ordered"], int(changed.sum()))
            data[2][0, -1] = 512
            with self.assertRaisesRegex(ValueError, "ordered Top-512 mismatch"):
                prompt_rank("test", 3, data, (inputs, pools), (inputs, tied), False)

    def test_fresh_short_selection_padding(self):
        class Data(dict):
            pass
        cpu, ordered = Data(), Data()
        req = Request(9, 3, 0, 7, False, True)
        cpu.batch = Batch(0, (req,))
        cpu.meta, ordered.meta = {"events":{}}, {"events":{}, "prefix":{}}
        cpu.desc, ordered.desc = {}, {}
        pos = torch.arange(7, dtype=torch.int32)
        ids = torch.where(pos <= pos[:, None], pos, -1)
        for layer in range(3, 24, 4):
            key = state_key(req, layer)
            cpu["state."+key+"position"] = torch.tensor([req.end])
            field = f"{layer}.{key}selected"
            cpu["trace."+field] = ids
            cpu.desc["trace."+field] = cpu.meta["events"][field] = describe(ids)
            field = f"{layer}.selected"
            ordered[field] = torch.nn.functional.pad(ids, (0, 2056-7), value=-1)
            ordered.desc[field] = describe(ordered[field])
            for rank in range(4):
                ordered.meta["events"][f"{rank}.{field}"] = ordered.desc[field]
                for name in ("pools", "tail"):
                    p = f"{rank}.{layer}.{name}.0"
                    ordered.desc[p] = ordered.meta["events"][p] = name
        self.assertEqual(prompt_changes(cpu, ordered), {})
        ordered["3.selected"][0, -1] = 0
        with self.assertRaisesRegex(ValueError, "invalid masked selection"):
            prompt_changes(cpu, ordered)

    def test_wrong_score_cache_source(self):
        batch = Batch(0, (Request(9, 3, 0, 7, False, True),))
        with TemporaryDirectory() as temp:
            path = Path(temp)
            x = {"input":torch.arange(7)}
            write(path/"cpu", batch, x, events={})
            write(path/"cache", batch, x, canonical="different", hashes=0, sdot=1)
            with self.assertRaisesRegex(ValueError, "wrong canonical"):
                cpu_queries(None, Snapshot(path/"cpu"), Snapshot(path/"cache"), {}, {})

    def test_large_decode_last_owner(self):
        class Data(dict):
            pass
        for n in (12, 16, 24, 32, 48, 64):
            cpu, ordered = Data(), Data()
            cpu.batch = Batch(n, tuple(Request(j, 1, 4096, 1, True, False) for j in range(n)))
            cpu.desc, ordered.desc, ordered.meta = {}, {}, {"events":{}}
            a = torch.full((1, 2051), -1, dtype=torch.int32)
            a[0, :2048] = torch.arange(2048)
            a[0, 2048] = 4096
            for i in range(3, 24, 4):
                for j, req in enumerate(cpu.batch.requests):
                    key = state_key(req, i)
                    cpu["trace."+str(i)+"."+key+"selected"] = a
                    cpu.desc["state."+key+"pools"] = key
                    for rank in range(4):
                        ordered.desc[f"{rank}.{i}.pools.{j}"] = key
                b = torch.nn.functional.pad(a.expand(n, -1), (0, 5), value=-1)
                if i == 23:
                    b[-1, :2048] += 4
                ordered[f"{i}.selected"] = b
                ordered.meta["events"][f"0.{i}.selected"] = describe(b)
            self.assertEqual({i:list(v) for i, v in changes(cpu, ordered).items()}, {23:[n-1]})

    def test_owner_and_slot_are_independent(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            reqs = (Request(8, 2, 4096, 1, True, False), Request(3, 4, 4096, 1, True, False))
            batch = Batch(2, reqs)
            cpu, ordered, events = {}, {}, {}
            for j, req in enumerate(reqs):
                old = Request(req.request_id, req.generation, 0, 4096, False, False)
                pools = {}
                for i in range(3, 24, 4):
                    key = state_key(req, i)
                    pools["state."+key+"pools"] = torch.tensor([j, i])
                    for rank in range(4):
                        ordered[f"{rank}.{i}.pools.{j}"] = torch.tensor([j, i])
                    pick = torch.full((1, 2051), -1, dtype=torch.int32)
                    pick[0, :2048] = torch.arange(2048)
                    pick[0, 2048] = 4096
                    cpu[f"trace.{i}.{key}selected"] = pick
                    y = ordered.setdefault(f"{i}.selected", torch.full((2, 2056), -1, dtype=torch.int32))
                    y[j, :2051] = pick[0]
                    if i == 11 and j == 1:
                        y[j, :2048] += 4
                    events[f"0.{i}.selected"] = describe(y)
                cpu.update(pools)
                # Prefix files in reverse request order must still match by ID and generation.
                write(root/f"{1-j}.safetensors", Batch(1-j, (old,)), pools, config={})
            write(root/"cpu", batch, cpu, config={})
            write(root/"ordered", batch, ordered, events=events)
            source = Snapshot(root/"cpu")
            self.assertEqual(prefix(root, source, 0), {})
            target = Snapshot(root/"ordered")
            delta = changes(source, target)
            self.assertEqual({k:list(v) for k,v in delta.items()}, {11:[1]})
            self.assertEqual(delta[11][1][0], "state.3.4.11.pools")
            target.desc["2.11.pools.1"] = target.desc["2.11.pools.0"]
            with self.assertRaisesRegex(ValueError, "pool hash"):
                changes(source, target)

    def test_reuse_larger_batch_queries_by_all_three_hashes(self):
        batch = Batch(1, [Request(4, 2, 4096, 1, True, False)])
        saved = {3: tuple(torch.arange(8).view(2, 4)+i for i in range(3))}
        events = {f"0.3.{k}":describe(v[:1]) for k,v in zip(("attn.pre", "iq", "iw"), saved[3])}
        with TemporaryDirectory() as temp:
            path = Path(temp)/"ordered"
            write(path, batch, {"input":torch.tensor([7])}, events=events)
            result = ordered_queries(None, Snapshot(path), {3:{}}, saved)
            for a, b in zip(result[3], saved[3]):
                self.assertTrue(torch.equal(a, b[:1]))
