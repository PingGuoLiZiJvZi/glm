"""CPU contract tests. G7 here exercises the local peer, not host-mapped DMA."""
import unittest
from dataclasses import replace

import torch

from glm_mega.protocol import Batch, Boundary, CONTEXT, Feedback, Replay, Request


def decode(i, generation=0, history=4096, pages=()):
    return Request(i, generation, history, 1, True, False, pages=pages)


def payload(n):
    rng = torch.Generator().manual_seed(n)
    hidden = torch.rand(n, 4096, dtype=torch.bfloat16, generator=rng)
    hidden[0, 0] = -0.
    return Boundary(hidden, torch.rand(n, 4, 4096, dtype=torch.bfloat16, generator=rng),
                    torch.rand(n, 4, 1, generator=rng), torch.rand(n, 4, 4, generator=rng))


class TestProtocol(unittest.TestCase):
    def test_description(self):
        for n, graph in [(3, 4), (9, 12), (17, 24), (33, 48), (63, 64)]:
            self.assertEqual(Batch(1, [decode(i) for i in range(n)]).graph, graph)
        requests = [decode(i) for i in range(32)]
        requests += [Request(32, 0, 0, 17, False, True), Request(33, 0, 0, 80, False, False)]
        batch = Batch(2, requests, tuple(reversed(range(129))))
        self.assertEqual((batch.mode, batch.graph, batch.n, batch.y), ("mixed", 256, 129, 33))
        self.assertEqual(batch.sample_rows, tuple(range(128, 96, -1)) + (80,))
        self.assertEqual(batch.mask, (True,) * 129 + (False,) * 127)
        self.assertEqual(Batch.agree([batch] * 4), batch)
        with self.assertRaises(ValueError):
            Batch.agree([batch] * 3 + [Batch(2, requests)])
        with self.assertRaises(ValueError):
            Batch(2, requests, graph=512)
        with self.assertRaises(ValueError):
            Batch(2, requests, row_map=(0,) * 129)
        with self.assertRaises(ValueError):
            Batch(2, [decode(0), decode(0, 1)])
        with self.assertRaises(ValueError):
            Batch(2, [decode(i) for i in range(65)])
        fb = Feedback.from_samples(batch, range(33))
        self.assertIsNone(fb.commits[-1].token)
        self.assertEqual(fb.commits[-2].token, 32)
        with self.assertRaises(ValueError):
            Feedback.from_samples(batch, range(34))

    def test_context(self):
        with self.assertRaises(ValueError):
            Request(0, 0, CONTEXT - 1, 2, False, True, CONTEXT - 1)
        b = Batch(0, [decode(0, history=CONTEXT - 2)])
        self.assertTrue(Feedback.from_samples(b, [42]).commits[0].finished)
        b = Batch(1, [Request(0, 0, CONTEXT - 1, 1, False, True, CONTEXT - 1)])
        self.assertEqual(b.y, 0)
        self.assertTrue(Feedback.from_samples(b, []).commits[0].finished)

    def test_g7_local(self):
        batches = [Batch(1, [decode(1)]), Batch(2, [Request(2, 0, 0, 4096, False, True)]),
                   Batch(3, [Request(3, 0, 0, 8192, False, False)])]
        peer = Replay(b.requests[0] for b in batches)
        a, b, c = batches
        peer.reserve(a)
        first = payload(1)
        peer.publish(a, first.pack())
        with self.assertRaises(RuntimeError):
            peer.publish(a, first.pack())
        with self.assertRaises(RuntimeError):
            peer.ack(Feedback.from_samples(a, [42]))
        peer.reserve(b)
        with self.assertRaises(BlockingIOError):
            peer.reserve(c)
        self.assertEqual(tuple(peer.waiting), (3,))

        for batch in (b, a, c):
            expected = first if batch == a else payload(batch.n)
            if batch != a:
                if batch == c:
                    peer.reserve(c)
                parts = expected.pack()
                self.assertEqual([p.numel() for p in parts], [10260 * batch.n] * 4)
                peer.publish(batch, parts)
            actual = peer.receive(batch)
            for name in ("hidden", "residual", "post", "comb"):
                self.assertTrue(torch.equal(getattr(expected, name).view(torch.uint8),
                                            getattr(actual, name).view(torch.uint8)))
            with self.assertRaises(RuntimeError):
                peer.receive(batch)
            fb = Feedback.from_samples(batch, [0x20100] * batch.y)
            ctrl, samples = fb.pack()
            self.assertEqual(samples, b'\x00\x01\x02\x00' * batch.y)
            received = Feedback.unpack(batch, ctrl, samples)
            self.assertEqual(received, fb)
            peer.ack(received)
            with self.assertRaises(RuntimeError):
                peer.ack(received)
        self.assertEqual(peer.active[3].committed, 8192)
        self.assertIsNone(peer.active[3].token)
        with self.assertRaises(ValueError):
            peer.reserve(Batch(4, [decode(3, history=8192)]))
        tail = Request(3, 0, 8192, 1, False, True, offset=8192)
        with self.assertRaises(ValueError):
            peer.reserve(Batch(4, [replace(tail, offset=0)]))
        final = Batch(4, [tail])
        peer.reserve(final)
        peer.publish(final, first.pack())
        peer.receive(final)
        peer.ack(Feedback.from_samples(final, [99]))
        self.assertEqual(peer.active[3].token, 99)
        peer.reserve(Batch(5, [decode(3, history=8193)]))

    def test_pipeline_capacity(self):
        req = [decode(i) for i in range(129)]
        peer = Replay(req)
        a, b, c = Batch(1, req[:64]), Batch(2, req[64:128]), Batch(3, req[128:])
        peer.reserve(a)
        peer.reserve(b)
        self.assertEqual((len(peer.active), tuple(peer.waiting)), (128, (128,)))
        parts = payload(64).pack()
        peer.publish(a, parts)
        peer.receive(a)
        peer.ack(Feedback.from_samples(a, range(64)))
        with self.assertRaises(BlockingIOError):
            peer.reserve(c)
        peer.publish(b, parts)
        peer.receive(b)
        peer.ack(Feedback.from_samples(b, range(64), finished=(78,)))
        peer.reserve(c)
        self.assertNotIn(78, peer.active)
        self.assertIn(128, peer.active)
        self.assertFalse(peer.waiting)

    def test_ownership(self):
        r = decode(0, pages=(12,))
        old, parts = Batch(1, [r]), payload(1).pack()
        peer = Replay([r])
        peer.reserve(old)
        with self.assertRaises(RuntimeError):
            peer.suspend(0, 0)
        peer.enqueue(decode(1, pages=(12,)))
        with self.assertRaises(ValueError):
            peer.reserve(Batch(2, [decode(1, pages=(12,))]))
        self.assertIn(1, peer.waiting)
        peer.publish(old, parts)
        peer.receive(old)
        old_fb = Feedback.from_samples(old, [7], finished=(0,))
        peer.ack(old_fb)

        new = Batch(2, [decode(0, generation=1, pages=(12,))])
        peer.enqueue(new.requests[0])
        peer.reserve(new)
        peer.publish(new, parts)
        peer.receive(new)
        with self.assertRaises(RuntimeError):
            peer.ack(old_fb)
        with self.assertRaises(ValueError):
            peer.ack(replace(old_fb, batch_id=2))
        self.assertEqual(peer.active[0].pending, 4097)
        self.assertEqual(peer.active[0].committed, 4096)
        peer.ack(Feedback.from_samples(new, [11]))
        peer.suspend(0, 1)
        again = Batch(3, [decode(0, 1, 4097, (13,))])
        with self.assertRaises(BlockingIOError):
            peer.reserve(again)
        with self.assertRaises(ValueError):
            peer.restored(0, 1, 4096)
        peer.restored(0, 1, 4097)
        peer.reserve(again)
        self.assertEqual(peer.active[0].token, 11)
        self.assertEqual(peer.active[0].pages, (13,))

    def test_format_rejections(self):
        data = payload(1)
        parts = data.pack()
        with self.assertRaises(ValueError):
            Boundary.unpack((parts[0][:-1], *parts[1:]))
        with self.assertRaises(ValueError):
            replace(data, post=data.post.bfloat16())
        b = Batch(1, [decode(2)])
        ctrl, samples = Feedback.from_samples(b, [42]).pack()
        with self.assertRaises(ValueError):
            Feedback.unpack(b, ctrl, samples[:-1])
        with self.assertRaises(ValueError):
            Feedback.unpack(b, ctrl, b'\xff' * 4)


if __name__ == "__main__":
    unittest.main()
