"""Queue and page ownership checks. No model or physical allocator involved."""
from dataclasses import replace
import unittest

from glm_mega.admission import Card
from glm_mega.protocol import CONTEXT, Feedback
from glm_mega.scheduling import Scheduler


def scheduler(pages=None):
    limits = [[Card(1 << 36) for _ in range(4)] for _ in range(2)]
    limits[1][2] = Card(1 << 36, pages=pages)
    return Scheduler(limits)


def ack(flight, tokens=None):
    return Feedback.from_samples(flight.batch, [7]*flight.batch.y if tokens is None else tokens)


class SchedulingTest(unittest.TestCase):
    def test_mixed_rows_and_curve(self):
        s = scheduler()
        for rid in range(32):
            s.enqueue(rid, [rid])
        first = s.next_batch()
        s.enqueue(32, [32]*17)
        s.enqueue(33, [33]*8193)
        mixed = s.next_batch([ack(first, range(32))], row_limit=129)
        b = mixed.batch
        self.assertEqual((b.n, b.graph, b.y), (129, 256, 33))
        self.assertEqual(b.sample_rows, tuple(range(32)) + (48,))
        self.assertEqual(b.row_map, tuple(range(129)))
        self.assertEqual(sum(b.mask), 129)
        self.assertEqual(mixed.tokens, tuple(range(32)) + (32,)*17 + (33,)*80)
        times = {128: 100, 256: 103, 512: 108, 1024: 199}
        m = s.next_batch([ack(mixed, [9]*32 + [154820])], times=times)
        self.assertEqual((m.batch.n, m.batch.y, m.batch.requests[-1].offset), (512, 32, 80))
        self.assertEqual(s.decision["curve"]["n"], 512)
        m = s.next_batch([ack(m)], times=times, row_limit=300)
        self.assertEqual((m.batch.n, s.decision["max_rows"]), (256, 300))
        end = s.next_batch([ack(m)])
        self.assertEqual(end.batch.y, 33)
        d = s.next_batch([ack(end)])
        self.assertEqual((d.batch.mode, d.batch.graph), ("decode", 48))

    def test_chunking(self):
        s = scheduler()
        s.enqueue(0, [1]*8192+[2], max_new_tokens=1)
        first = s.next_batch()
        self.assertEqual((first.batch.n, first.batch.y), (8192, 0))
        last = s.next_batch([ack(first)])
        self.assertEqual((last.tokens, last.batch.y, last.batch.graph), ((2,), 1, 128))
        self.assertIsNone(s.next_batch([ack(last)]))
        self.assertEqual(s.delivered, [(0, 1, 7)])
        for i in range(63):
            s.enqueue(i, [3])
        prompt = s.next_batch()
        s.enqueue(63, list(range(16385)))
        a = s.next_batch([ack(prompt)])
        self.assertEqual((a.batch.n, a.batch.y, a.batch.requests[-1].length), (8192, 63, 8129))
        b = s.next_batch([ack(a, [154820]+[4]*62)])
        c = s.next_batch([ack(b)])
        self.assertEqual((b.batch.y, c.batch.y, c.batch.graph), (62, 63, 256))
        self.assertEqual(a.tokens[63:]+b.tokens[62:]+c.tokens[62:], tuple(range(16385)))
        self.assertEqual(c.batch.requests[-1].history, 16259)

    def test_two_flights(self):
        s = scheduler()
        for i in range(129):
            s.enqueue(i, [i])
        a, b = s.next_batch(), s.next_batch()
        self.assertEqual((len(s.active), list(s.waiting)), (128, [128]))
        self.assertIsNone(s.next_batch())
        self.assertEqual(s.decision["plan"]["action"], "backpressure")
        f = ack(a, [154820]*2 + [7]*62)
        s.commit(f)
        s.enqueue(0, [2], generation=2)
        c = s.next_batch()
        self.assertEqual([r.request_id for r in c.batch.requests[-2:]], [128, 0])
        self.assertEqual(c.batch.requests[-1].generation, 2)
        self.assertEqual(len({p for v in s.active.values() for p in v.pages}), 128)
        with self.assertRaises(ValueError):
            s.commit(f)
        bad = ack(c)
        bad = replace(bad, commits=bad.commits[:-1]+(replace(bad.commits[-1], generation=1),))
        with self.assertRaises(ValueError):
            s.commit(bad)
        self.assertEqual(len(s.delivered), 64)
        for flight in (c, b):
            s.commit(ack(flight, [154820]*64))
        self.assertFalse(s.active or s.flights)
        with self.assertRaises(ValueError):
            s.enqueue(0, [3], generation=1)

    def test_context(self):
        s = scheduler()
        with self.assertRaises(ValueError):
            s.enqueue(1, [0]*(CONTEXT+1))
        s.enqueue(1, [1]*(CONTEXT-2))
        for _ in range(128):
            a = s.next_batch()
            s.commit(ack(a))
        last = s.next_batch()
        self.assertEqual(last.batch.requests[0].history, CONTEXT-2)
        self.assertEqual(last.tokens, (7,))
        self.assertIsNone(s.next_batch([ack(last)]))
        self.assertEqual(len(s.delivered), 2)

    def test_eviction_and_rebuild(self):
        s = scheduler(pages=75)
        # Occupy 64 pages. Three decode requests cross a page boundary next.
        for i in range(64):
            s.enqueue(i, [i]*(128 if i < 3 else 1))
        for rid, n in ((64, 127), (65, 255), (66, 1023)):
            s.enqueue(rid, [rid]*n)
        a, b = s.next_batch(), s.next_batch()
        # No eviction of the in-flight owners.
        self.assertIsNone(s.next_batch([ack(a)]))
        self.assertEqual(s.decision["plan"]["action"], "defer")
        self.assertIsNone(s.next_batch([ack(b, [15, 16, 17])]))
        release = s.release
        self.assertEqual(release.owners, ((64, 1), (65, 1)))
        s.confirm_release(release.epoch, 0)
        self.assertTrue({64, 65}.issubset(s.active))
        self.assertIsNone(s.next_batch())
        with self.assertRaises(ValueError):
            s.confirm_release(release.epoch, 0)
        s.confirm_release(release.epoch, 1)
        run = s.next_batch()
        self.assertEqual((len(run.batch.requests), run.batch.y), (64, 64))
        rebuilt = s.next_batch([ack(run, [154820]*64)])
        self.assertEqual(rebuilt.rebuilding, (64, 65))
        self.assertEqual(rebuilt.batch.y, 1)
        self.assertEqual(rebuilt.tokens, (17,)+(64,)*127+(65,)*255)
        d = s.next_batch([ack(rebuilt, [18])])
        self.assertEqual(d.tokens, (18, 15, 16))
        self.assertEqual(sum(r in (64, 65) for r, g, t in s.delivered), 2)
