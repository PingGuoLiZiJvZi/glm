"""Additional G1–G6 control checks with one short Cube op and no GLM weights.

The device owns admission, graph selection, page tables and token placement.
These fixtures do not measure stage latency, model state or joint throughput.
"""
import argparse
from contextlib import contextmanager
from dataclasses import replace

import torch

from .admission import Card
from .budget import V
from .control_test import check, create, feedback
from .protocol import CONTEXT, Feedback
from .resident import halves
from .runtime import devices
from .scheduling import Scheduler

I = torch.int32


@contextmanager
def control(dev, **geometry):
    s = create(dev, **geometry)
    pending = {}
    epoch = 0

    def run(*, feedback=None, **options):
        nonlocal epoch
        out = s.command(feedback=feedback, **options)
        if feedback:
            del pending[feedback.batch_id]
        if out.action == "run":
            pending[out.batch.batch_id] = out
        epoch = out.status[9]
        return out

    s.start()
    try:
        yield s, run
    finally:
        # INVALID already synchronized and stopped the session in collect().
        if s.active:
            for out in pending.values():
                s.command(kind=2, feedback=feedback(out, finish=True))
            args = dict(release_epoch=epoch, confirmed=3) if epoch else {}
            if s.command(kind=3, **args).action != "exit":
                raise RuntimeError("control session did not exit")


def pages(s, slot, count):
    ids = s.dev.get(s.pages + slot*8192*4, count, I).tolist()
    assert len(set(ids)) == count and min(ids) >= 0 and max(ids) < s.page_limit
    return ids


def g1_g2(dev):
    with control(dev, slots=34, pages=65) as (s, run):
        def guarded(ids, graph, **kwargs):
            dev.put(torch.full((graph,), -1, dtype=I), s.p.ids)
            dev.put(torch.full((graph, 16), -123, dtype=I), s.p.out)
            o = run(**kwargs)
            n = len(ids)
            assert (o.batch.n, o.batch.graph) == (n, graph)
            check(s, o, ids)
            assert (dev.get(s.p.ids + n*4, graph-n, I) == -1).all()
            assert (dev.get(s.p.out + n*64, (graph-n, 16), I) == -123).all()
            return o

        for i in range(32):
            s.offer(i, [i])
        initial = run()
        s.offer(32, list(range(100, 117)))
        s.offer(33, list(range(200, 281)))
        mixed = guarded([*range(7000, 7032), *range(100, 117), *range(200, 280)],
                        256, feedback=feedback(initial), row_limit=129)
        assert mixed.batch.sample_rows == (*range(32), 48)
        assert s.state()[33, [2, 6, 15]].tolist() == [0, 80, 0]
        tail = guarded([280], 128, feedback=feedback(mixed, finish=True))
        assert tail.owners == (33,) and tail.batch.requests[0].offset == 80
        assert s.state()[33, [2, 6, 15]].tolist() == [80, 81, 0]
        decode = run(feedback=feedback(tail))
        check(s, decode, [7000])
        assert decode.batch.graph == 1 and decode.batch.requests[0].history == 81
        done = run(feedback=feedback(decode, finish=True), kind=2)
        assert done.action == "drained" and done.status[6:9] == [0, 0, 0]
        print("G1 padding untouched, graphs 256 -> 128 -> 1, mixed Y=33", flush=True)

        s.offer(34, list(range(8193)), max_tokens=1)
        first = run()
        check(s, first, range(8192))
        assert first.batch.n == 8192 and first.batch.y == 0
        prefix = pages(s, first.slots[0], 64)
        last = guarded([8192], 128, feedback=feedback(first))
        assert last.slots == first.slots and last.batch.requests[0].offset == 8192
        assert last.batch.y == 1 and pages(s, last.slots[0], 65)[:64] == prefix
        done = run(feedback=feedback(last), kind=2)
        assert done.action == "drained" and done.status[6:9] == [0, 0, 0]
        assert s.state()[34, [0, 2, 15]].tolist() == [3, 8193, 1]
        print("G2 8192+1, prefix pages retained, exactly one delivery", flush=True)


def g3(dev):
    with control(dev, limit=256, slots=128, pages=129, capacity=258) as (s, run):
        for i in range(128):
            s.offer(i, [i], max_tokens=1 if i == 0 else 8)
        s.offer(128, [500, 501])
        s.offer(129, list(range(1000, 1170)))
        a, b = run(), run()
        assert b.status[7:9] == [128, 2]
        # Request 0 hits its token cap. The replay peer marks request 1 EOS.
        ack = Feedback.from_samples(a.batch, [7000, 154820, *range(7002, 7064)], [1])
        c = run(feedback=ack)
        assert c.owners == (*range(2, 64), 128, 129)
        assert c.slots[-2:] == a.slots[:2] and not set(c.slots).intersection(b.slots)
        assert c.status[6:9] == [129, 128, 2]
        check(s, c, [*range(7002, 7064), 500, 501, *range(1000, 1170)])
        hold = run(feedback=feedback(c, finish=True), kind=2)
        assert hold.action == "blocked" and hold.status[6:9] == [64, 64, 1]
        done = run(feedback=feedback(b, finish=True), kind=2)
        assert done.action == "drained" and done.status[6:9] == [0, 0, 0]

        for i in range(128):
            s.offer(i, [2000+i], generation=2)
        a, b = run(), run()
        assert len(set(a.slots+b.slots)) == 128 and b.status[8] == 2
        assert all(r.generation == 2 for r in a.batch.requests+b.batch.requests)
        check(s, b, range(2064, 2128))
        hold = run(feedback=feedback(a, finish=True), kind=2)
        assert hold.action == "blocked"
        before = s.state()
        # Corrupt only the generation of the last wire record. All 64 records
        # must be rejected atomically. INVALID terminates this isolated entry.
        batch_id = s.prepare(kind=2, feedback=feedback(b, finish=True))
        address = s.acks + (s.seq % s.ring)*4096 + 63*64 + 7*4
        dev.put(torch.tensor([1], dtype=I), address)
        s.submit(batch_id)
        try:
            s.collect()
        except RuntimeError:
            if s.active or s.seq != s.acknowledged:
                raise
            status = dev.get(s.status + ((s.seq-1) % s.ring)*128, 11, I)
            if status[0] != 7 or status[10]:
                raise
            assert torch.equal(before, s.state())
            print("G3 partial replacement, refill 128, stale feedback rejected atomically",
                  flush=True)
        else:
            raise AssertionError("stale generation accepted")


def g4(dev):
    # An independent CPU forecast takes the tightest of eight synthetic limits.
    # The device receives the corresponding physical page count and a synthetic
    # curve. No measured M-series throughput is claimed.
    times = {128: 100, 256: 103, 512: 108, 1024: 199}
    limits = [[Card(1 << 36) for _ in range(4)] for _ in range(2)]
    limits[1][2] = Card(1 << 36, pages=42)
    cpu = Scheduler(limits)
    with control(dev, limit=1024, slots=35, pages=42) as (s, run):
        def offer(i, n, cap=16):
            ids = [i]*n
            s.offer(i, ids, max_tokens=cap)
            cpu.enqueue(i, ids, max_new_tokens=cap)

        def step(ack=None):
            ref = cpu.next_batch([ack] if ack else (), times=times if ack else None,
                                 row_limit=1024)
            out = run(feedback=ack, times=times if ack else None, batch_id=ref.batch.batch_id)
            logical = tuple(replace(r, pages=()) for r in ref.batch.requests)
            assert out.batch == replace(ref.batch, requests=logical)
            assert out.status[4] == cpu.decision["max_rows"]
            check(s, out, ref.tokens)
            return out

        offer(0, 1024, 1)
        holder = step()
        for i in range(1, 33):
            offer(i, 1)
        active = step()
        offer(33, 1216, 1)
        offer(34, 33, 1)
        limited = step(feedback(active))
        assert (limited.status[4], limited.batch.n) == (288, 256)
        release = feedback(holder)
        hold = run(feedback=release, kind=2)
        assert hold.action == "blocked"
        cpu.commit(release)
        out = step(feedback(limited))
        assert (out.status[4], out.batch.n) == (1024, 512)
        rows = [limited.batch.n, out.batch.n]
        while out.batch.mode != "decode" and len(rows) < 8:
            out = step(feedback(out))
            rows.append(out.batch.n)
        assert rows[-2:] == [65, 32] and out.batch.mode == "decode"
        print("G4 synthetic CPU/device selections, 8 pages held then freed", rows, flush=True)


def g5(dev):
    with control(dev, slots=1, pages=8192, capacity=2) as (s, run):
        ids = torch.arange(CONTEXT-2, dtype=I) % V
        s.offer(10, ids)
        ack = None
        for start in range(0, len(ids), 8192):
            out = run(feedback=ack)
            r, = out.batch.requests
            stop = min(start+8192, len(ids))
            assert (r.history, r.offset, r.end, r.last) == (start, start, stop, stop == len(ids))
            assert out.status[6] == (stop+127)//128
            if r.last:
                check(s, out, ids[start:stop].tolist())
            ack = feedback(out)
        assert pages(s, 0, 8192)[-1] == 8191
        last = run(feedback=ack)
        check(s, last, [7000])
        assert last.batch.graph == 1 and last.batch.requests[0].history == CONTEXT-2
        final = Feedback.from_samples(last.batch, [7001])
        assert final.commits[0].finished
        done = run(feedback=final)
        assert done.action == "idle" and done.status[6:9] == [0, 0, 0]
        assert s.state()[0, [0, 2, 15]].tolist() == [3, CONTEXT-1, 2]
        ptr, capacity = s.allocations[0]
        assert capacity == CONTEXT and dev.get(ptr+4*(CONTEXT-1), 1, I).item() == 7001

        too_long = torch.zeros(CONTEXT+1, dtype=I)
        try:
            s.offer(11, too_long)
        except ValueError:
            pass
        else:
            raise AssertionError("host accepted an overlong prompt")
        # Separately exercise device rejection, with a real backing allocation.
        index = s.offer(11, [0])
        record = s.state()[index].clone()
        record[3] = record[14] = len(too_long)
        record[12:14] = torch.tensor(halves(dev.put(too_long)), dtype=I)
        dev.put(record, s.owners+index*128)
        rejected = run()
        assert rejected.action == "idle" and rejected.status[6:9] == [0, 0, 0]
        assert s.state()[index, :3].tolist() == [5, -1, 0]
        print("G5 synthetic prompt and last decode filled 1M, host and device rejected 1M+1",
              flush=True)


def g6(dev):
    with control(dev, limit=2048, slots=4, pages=14) as (s, run):
        s.offer(0, [9]*384)
        holder = run()
        for i, n in enumerate((128, 256, 1024), 1):
            s.offer(i, [i]*n)
        active = run()
        assert active.status[6:9] == [14, 4, 2]
        held = pages(s, holder.slots[0], 3)
        before = [pages(s, slot, count) for slot, count in zip(active.slots, (1, 2, 8))]
        wait = run(feedback=feedback(active))
        assert wait.action == "blocked" and wait.status[6:10] == [14, 4, 1, 0]
        assert s.state()[:, 0].tolist() == [2, 1, 1, 1]
        assert pages(s, holder.slots[0], 3) == held
        exact = run(feedback=feedback(holder, finish=True))
        assert exact.status[6:10] == [14, 3, 1, 0] and exact.slots == active.slots
        check(s, exact, [7000, 7001, 7002])
        after = [pages(s, slot, count) for slot, count in zip(exact.slots, (2, 3, 9))]
        assert [p[:-1] for p in after] == before
        assert {p[-1] for p in after} == set(held)
        assert len({i for seq in after for i in seq}) == 14
        print("G6 blocked on 3 in-flight pages, exact fit after ACK, no eviction", flush=True)


def main():
    cases = {f.__name__: f for f in (g1_g2, g3, g4, g5, g6)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default="build/libglm_mega.so")
    parser.add_argument("--case", choices=cases)
    args = parser.parse_args()
    with devices(args.library) as (dev,):
        for case in ([args.case] if args.case else cases):
            cases[case](dev)


if __name__ == "__main__":
    main()
