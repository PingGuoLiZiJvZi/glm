"""Isolate page starvation and same-round generation reuse without GLM weights."""
import argparse
from contextlib import contextmanager

import torch

from .control_test import check, create, feedback
from .runtime import devices


@contextmanager
def probe(dev):
    # Each case has at most one flight. INVALID ends this entry, so never
    # submit an exit ticket to a session already stopped by collect().
    s = create(dev, limit=128, slots=1, pages=1, capacity=2)
    last = None

    def command(**kwargs):
        nonlocal last
        last = s.command(**kwargs)
        return last

    s.start()
    try:
        yield s, command
    finally:
        if s.active:
            args = {}
            if last and last.action == "run":
                args["feedback"] = feedback(last, finish=True)
            elif last and last.action == "release":
                args.update(release_epoch=last.status[9], confirmed=3)
            if s.command(kind=3, **args).action != "exit":
                raise RuntimeError("control probe did not exit")


def no_victim(dev):
    # The owner needs a second page, and every allocated page is its own.
    # Replaying its first page cannot free room for the next position.
    with probe(dev) as (s, command):
        ids = list(range(129))
        s.offer(71, ids)
        first = command()
        check(s, first, ids[:128])
        assert first.batch.n == 128 and first.batch.y == 0
        out = command(feedback=feedback(first))
        if out.action == "blocked":
            state = s.state()[0]
            assert state[:3].tolist() == [1, 0, 128] and not state[4] and not state[15]
            assert out.status[6:10] == [1, 1, 0, 0]
            print("no_victim blocked, committed 128, page retained", flush=True)
            return True
        assert out.action == "release" and s.state()[0, 0].item() == 4
        epoch = out.status[9]
        rebuilt = command(release_epoch=epoch, confirmed=3)
        check(s, rebuilt, ids[:128])
        assert rebuilt.batch.n == 128 and rebuilt.batch.y == 0
        assert s.state()[0, 4].item() == 128
        again = command(feedback=feedback(rebuilt))
        state = s.state()[0]
        assert again.action == "release" and again.status[9] > epoch
        assert state[:3].tolist() == [4, 0, 128] and not state[15]
        print("no_victim repeated release", epoch, again.status[9],
              "after rebuilding the same 128 rows", flush=True)
        return False


def replace_generation(dev):
    with probe(dev) as (s, command):
        s.offer(72, [11], generation=1)
        first = command()
        check(s, first, [11])
        s.offer(72, [21, 22], generation=2)
        try:
            second = command(feedback=feedback(first, finish=True))
        except RuntimeError:
            # Distinguish device INVALID from an ACL failure or watchdog.
            if s.active or s.seq != s.acknowledged:
                raise
            address = s.status + (s.seq-1) % s.ring * 128
            status = dev.get(address, 11, torch.int32).tolist()
            if status[0] != 7 or status[10]:
                raise
            old, new = s.state()
            assert old[:3].tolist() == [2, 0, 0] and old[6] == 1 and not old[15]
            assert new[:3].tolist() == [0, -1, 0]
            print("replace_generation INVALID before commit, old generation still in flight",
                  flush=True)
            return False
        check(s, second, [21, 22])
        assert second.owners == (1,) and second.slots == first.slots
        assert second.batch.requests[0].generation == 2
        old, new = s.state()
        assert old[:3].tolist() == [3, -1, 1] and old[15] == 1
        assert new[:3].tolist() == [2, 0, 0] and new[6] == 2 and not new[15]
        print("replace_generation committed generation 1 before admitting generation 2",
              flush=True)
        return True


def main():
    cases = {f.__name__: f for f in (no_victim, replace_generation)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", default="build/libglm_mega.so")
    parser.add_argument("--case", choices=cases)
    args = parser.parse_args()
    selected = [args.case] if args.case else list(cases)
    with devices(args.library) as (dev,):
        failed = [name for name in selected if not cases[name](dev)]
    if failed:
        raise SystemExit("failed control checks " + ", ".join(failed))


if __name__ == "__main__":
    main()
