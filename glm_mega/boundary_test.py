"""Single-card resident op 27. Exercise both payload banks without weights."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import torch

from .protocol import Feedback, ROW_BYTES
from .resident import Session, freeze, halves
from .routed import Routed
from .runtime import devices
from .snapshot import compare


WIDTHS = (2048, 8192, 4, 16)


def ack(o):
    return Feedback.from_samples(o.batch, [7001]*o.batch.y,
                                 [r.request_id for r in o.batch.requests])


class Probe:
    def __init__(self, d, limit):
        self.p = p = Routed(d, None, limit, 128)
        p.r = 3  # Exercise the highest quarter of each flattened field.
        p.ids = d.alloc(limit*4)
        self.inputs = tuple(d.alloc(limit*4*w, zero=True) for w in WIDTHS)
        p.publish(self.inputs, double=True)
        freeze(p, limit)
        self.s = Session(p, 128, 256, limit=limit)
        self.live = {}

    def run(self, batch_id, n, bank, feedback=None):
        # Only this logical rank's quarter of each input is used by op 27.
        rng = torch.Generator().manual_seed(2700+batch_id)
        expected = torch.randint(256, (n*(ROW_BYTES//4),), generator=rng, dtype=torch.uint8)
        start = 0
        for ptr, width in zip(self.inputs, WIDTHS, strict=True):
            size = n*width
            self.p.dev.put(expected[start:start+size], ptr+self.p.r*size)
            start += size
        o = self.s.command(batch_id=batch_id, feedback=feedback)
        if feedback:
            del self.live[feedback.batch_id]
        if o.action != "run":
            raise ValueError(f"expected RUN, got {o.action}")
        self.live[batch_id] = (o, expected)
        if (o.batch.n != n or o.status[8] != len(self.live) or
                o.status[11:15] != [bank, batch_id, self.s.acknowledged, len(expected)]):
            raise ValueError(f"incorrect publication {o.status[:15]}")
        return o

    def check(self):
        for batch_id, (o, expected) in self.live.items():
            bank = o.status[11]
            value = self.p.dev.get(self.p.shards[bank], expected.shape, torch.uint8)
            compare(batch_id, 23, f"bank.{bank}", expected, value)

    def control(self, action, kind=2, finish=None, **kwargs):
        o = self.s.command(kind=kind, feedback=ack(finish) if finish else None, **kwargs)
        if finish:
            del self.live[finish.batch.batch_id]
        if o.action != action or o.status[8] != len(self.live):
            raise ValueError(f"expected {action}, got {o.action} {o.status[:15]}")


@contextmanager
def probe(d, limit=128):
    p = Probe(d, limit)
    p.s.start()
    try:
        yield p
    finally:
        # INVALID already stopped the entry. Never enqueue after that point.
        if p.s.active and p.s.seq == p.s.acknowledged:
            for o, _ in p.live.values():
                p.s.command(kind=2, feedback=ack(o))
            if p.s.command(kind=3).action != "exit":
                raise RuntimeError("boundary probe did not exit")


def banks(d):
    with probe(d, 8192) as p:
        s = p.s
        s.offer(10, [11])
        a = p.run(0, 1, 0)
        p.control("blocked")
        s.offer(11, [12]*4096)
        # Both the batch IDs and the submission tickets have equal parity.
        b = p.run(18, 4096, 1)
        s.offer(12, [13]*8192)
        for _ in range(s.ring):
            p.control("blocked", kind=1, batch_id=40)
        p.control("blocked", kind=3)
        p.check()
        # Release the newer batch first, then reuse its bank in this command.
        c = p.run(40, 8192, 1, ack(b))
        p.check()
        p.control("blocked", finish=a)
        s.offer(10, [14], generation=2)
        fresh = p.run(55, 1, 0)
        p.check()
        p.control("blocked", finish=c)
        p.control("drained", finish=fresh)
        p.control("exit", kind=3)
    print("op27 delayed consume, crossed tickets, ring wrap, backpressure and out-of-order ACK exact")


def invalid(d, stale_generation):
    with probe(d) as p:
        s = p.s
        rid, gen = (1 << 63)+71, (1 << 32)+1
        s.offer(rid, [12], generation=gen)
        a = p.run(8, 1, 0)
        p.control("drained", finish=a)
        s.offer(rid, [13], generation=gen+1)
        if stale_generation:
            b = p.run(16, 1, 0)
            ticket = s.prepare(kind=2, feedback=ack(b))
            # Keep owner, batch, rid and position current. Change only generation.
            ptr = s.acks+(s.seq % s.ring)*4096+7*4
            d.put(torch.tensor(halves(gen), dtype=torch.int32), ptr)
        else:
            # Reusing a completed batch ID with a ready new owner must fail.
            ticket = s.prepare(batch_id=8)
        state = s.state()
        counts = d.get(s.counter, 14, torch.int32)
        s.submit(ticket)
        try:
            s.collect()
        except RuntimeError:
            if s.active or s.seq != s.acknowledged:
                raise
            status = d.get(s.status+(s.seq-1)%s.ring*128, 15, torch.int32)
            if status[0] != 7 or status[10]:
                raise
        else:
            raise ValueError("invalid publication or feedback was accepted")
        compare(8, "control", "owner", state, s.state())
        # Offering a new owner can advance the offered count before rejection.
        after = d.get(s.counter, 14, torch.int32)
        compare(8, "control", "reservations", counts[7:], after[7:])
        compare(8, "control", "pages and flights", counts[:6], after[:6])
        p.check()
    print("op27 rejected", "old generation" if stale_generation else "recycled batch ID",
          "without touching the flight")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=Path("build/libglm_mega.so"))
    args = parser.parse_args()
    with devices(args.library) as (d,):
        banks(d)
        invalid(d, True)
        invalid(d, False)


if __name__ == "__main__":
    main()
