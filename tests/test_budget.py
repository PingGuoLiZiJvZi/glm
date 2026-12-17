import json
import math
from pathlib import Path
from types import SimpleNamespace
import unittest

from glm_mega.budget import (
    budget, cases, example_load, example_table, knee, layer_load, old_positions,
    reference_budget, resource_ms, stage_work,
)
from glm_mega.timing import DEV, FRONT, Span, measure, measure_batch, pipeline, summarize


def trace(n):
    balanced = [72*r + i for r in range(4) for i in (0, 1)]
    return {l: [balanced] * n for l in range(3, 45)}


class BudgetTest(unittest.TestCase):
    def test_document(self):
        doc = (Path(__file__).resolve().parents[1] / "验收与性能指标.md").read_text()
        table = doc.split("## 2. 逐批预算")[1].split("## 3.")[0].splitlines()
        self.assertEqual(len(list(cases())), 27)
        self.assertEqual(list(example_table()), [line for line in table if line.startswith("| ")])
        mixed = {}
        for name, req, y in cases():
            if name.startswith("M"):
                mixed[int(name[1:])] = budget(req, y, example_load, None)[3]
        result = knee(mixed)
        self.assertEqual(result["n"], 4096)
        self.assertEqual(round(result["q"]), 27885)
        self.assertEqual(round(result["gap"], 4), 0.1805)
        self.assertEqual(knee({128: 1, 256: 1, 512: 1})["n"], 512)
        self.assertEqual(knee({128: 10})["n"], 128)

    def test_d1_work(self):
        pp0, pp1 = stage_work([(4096, 1)], 1, example_load, None)
        self.assertEqual([c.hbm for c in pp0], [3134240436, 3058644660, 3184637620, 2957850292])
        self.assertEqual([round(v, 4) for v in resource_ms(pp1)], [0.0128, 4.0646, 0.0045])

    def test_moving_hotspot(self):
        req = [(0, 2)]
        routes = trace(2)
        routes[3] = routes[4] = [list(range(8))] * 2
        old = {l: 0 for l in range(3, 45, 4)}
        fixed = reference_budget(req, 1, routes, old)
        routes[4] = [list(range(72, 80))] * 2
        moved = reference_budget(req, 1, routes, old, stage=0)
        self.assertEqual(moved["load"][4], ((0, 0), (8, 16), (0, 0), (0, 0)))
        self.assertEqual(moved["pp0"]["resources"]["hbm"]["ranks"], [0, 1])
        a = fixed["pp0"]["work"][0]
        b = moved["pp0"]["work"][0]
        self.assertEqual(a["hbm"]-b["hbm"], 8*25198592)
        self.assertEqual(a["int8"]-b["int8"], 16*50331648)
        self.assertNotIn("batch_ms", moved)
        self.assertEqual(fixed["pp1"], reference_budget(req, 1, routes, old, stage=1)["pp1"])
        self.assertEqual(layer_load(routes[4], [i%4 for i in range(288)]), ((2, 4),)*4)
        for ids in ([1]*8, list(range(-1, 7)), list(range(281, 289))):
            with self.assertRaises(ValueError):
                layer_load([ids])
        with self.assertRaises(ValueError):
            layer_load(routes[4], [0]*288)
        with self.assertRaises(ValueError):
            reference_budget([(0, 1)], 1, routes, old)

    def test_dsa_old(self):
        self.assertEqual(old_positions([(3, 2), (2, 1)], [range(4), range(5), [0, 1, 2, -1]]), 5)
        self.assertEqual(old_positions([(2051, 1)], [range(4, 2052)]), 2047)
        self.assertEqual(old_positions([(2051, 1)], [range(2048)]), 2048)
        with self.assertRaises(ValueError):
            old_positions([(2051, 1)], [[*range(2047), 2048]])
        with self.assertRaises(ValueError):
            budget([(2051, 1)], 1, example_load, None)


class TimingTest(unittest.TestCase):
    def setUp(self):
        old = {l: 2048 for l in range(3, 45, 4)}
        self.plan = reference_budget([(4096, 1)], 1, trace(1), old)
        self.kw = dict(version="test", timebase="ns", scenario="D1", graph=1, decode=1,
                       reference="trace", prefill=0, first_tokens=0, correct=True)

    def test_independent(self):
        limit = math.floor(self.plan["pp0"]["limit_ms"] * 1e6)
        spans = [Span(7, "pp0", c, c-8, limit+c-11) for c in DEV]
        args = dict(self.kw, scope="pp0", phase="first", batch_id=7, generated=0)
        report = measure(self.plan, spans, **args)
        self.assertEqual(report["status"], "ok")
        spans[-1] = Span(7, "pp0", 11, 3, limit+1)
        self.assertEqual(measure(self.plan, spans, **args)["status"], "timeout")
        with self.assertRaises(ValueError):
            measure(self.plan, spans[:-1], **args)
        with self.assertRaises(ValueError):
            measure(self.plan, spans, **dict(args, batch_id=8))

    def test_joint(self):
        rows = []
        for i in range(3):
            spans = []
            for part, cards, start, end in (("pp0", FRONT, 0, 3), ("forward", FRONT, 3, 4),
                                            ("pp1", DEV, 4, 7), ("feedback", FRONT, 7, 8)):
                spans.extend(Span(i, part, c, (i*4+start)*10**6, (i*4+end)*10**6)
                             for c in cards)
            rows.append(measure(self.plan, spans, batch_id=i, scope="joint", phase="steady",
                                generated=1, **self.kw))
        summary, = summarize(rows)
        self.assertTrue(summary["enough_samples"])
        self.assertEqual(summary["median_ms"], 8)
        group = pipeline(rows[::-1])
        self.assertEqual(group["interval_ms"], 4)
        self.assertEqual(group["wall_ms"], 16)
        self.assertEqual(group["generated_tps"], 187.5)
        self.assertIsNone(pipeline(rows[:1])["interval_ms"])
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1])
        json.dumps(rows, allow_nan=False)

    def test_context_full(self):
        r = SimpleNamespace(history=2**20-1, length=1, decode=True, sample=False,
                            request_id=9, generation=2)
        batch = SimpleNamespace(requests=[r], n=1, y=0, graph=1, batch_id=5,
                                row_map=(0,), sample_rows=())
        spans = [Span(5, "pp1", c, 0, 10**6) for c in DEV]
        kw = dict(self.kw, scenario="G5", phase="switch", scope="pp1", generated=0)
        del kw["decode"], kw["graph"]
        with self.assertRaises(ValueError):
            measure_batch(self.plan, spans, batch, **kw)
        plan = reference_budget([(r.history, 1)], 0, trace(1), self.plan["old"], stage=1)
        result = measure_batch(plan, spans, batch, **kw)
        self.assertEqual((result["generated_tps"], result["sample_rows"]), (0, ()))


if __name__ == "__main__":
    unittest.main()
