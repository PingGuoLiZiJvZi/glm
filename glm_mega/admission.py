"""CPU admission oracle. Forecasts never mutate the owner or free pages."""
from dataclasses import dataclass

from .budget import DECODE, PREFILL, knee

PAGE = 128
CONTEXT = 1 << 20


@dataclass(frozen=True)
class Card:
    """Capacity after static allocations, including existing reservations.

    Optional pages caps an isolated KV pool. One logical page reserves a
    128-position KV page and matching complete index pools in every DSA layer.
    """
    bytes: int
    pages: int | None = None

    def __post_init__(self):
        if self.bytes < 0 or (self.pages is not None and self.pages < 0):
            raise ValueError("negative capacity")


def state_bytes(stage, requests, pages):
    """Independent counterpart of weights.capacity with 512-byte alignment."""
    kda, dsa = ((18, 6), (16, 5))[stage]
    fixed = kda * 1_085_440 + dsa * (3 * 1024)
    page = dsa * (1024 * PAGE + 256 * (PAGE // 4))
    table = ((4 * dsa * pages + 511) // 512) * 512
    return fixed * requests + page * pages + table


def _pages(length):
    return (length + PAGE - 1) // PAGE


def _victims(candidates, fits):
    # For equal freed page counts, more small requests free at least as
    # much fixed state on both stages. Keep only that subset (as a bitset).
    states = {0: 0}
    best = None
    candidates.sort()
    for i, (size, _) in enumerate(candidates):
        if best and size >= best[0]:
            break
        for pages, bits in list(states.items()):
            total = pages + size
            mask = bits | (1 << i)
            if best and total >= best[0]:
                continue
            if states.get(total, 0).bit_count() >= mask.bit_count():
                continue
            if fits(mask.bit_count(), total):
                best = total, mask
            else:
                states[total] = mask
    if best is None:
        return ()
    return tuple(rid for i, (_, rid) in enumerate(candidates) if best[1] & (1 << i))


def forecast(active, blocks, limits, *, releasable=()):
    """Check the next batch against limits[stage][rank].

    active maps IDs to protocol.Progress. blocks maps IDs to new row counts
    (new IDs start at 0). A release proposal still owns all its pages. Repeat
    admission after both stages acknowledge suspension. Omit releasable to
    test whether the batch fits immediately.
    """
    if len(limits) != 2 or any(len(stage) != 4 for stage in limits):
        raise ValueError("expected two stages of four cards")
    if (len(active) > 128 or len(blocks) > 64 or sum(blocks.values()) > 8192
            or any(type(p) is not int or p <= 0 for p in blocks.values())):
        raise ValueError("invalid batch")
    pages = {}
    for rid, state in active.items():
        if state.pending is not None and rid in blocks:
            raise BlockingIOError("request still in flight")
        reserved = state.pending if state.pending is not None else state.committed + blocks.get(rid, 0)
        if not 0 <= state.committed <= reserved <= CONTEXT:
            raise ValueError("invalid reservation")
        pages[rid] = max(len(state.pages), _pages(reserved))
    pages.update({rid: _pages(p) for rid, p in blocks.items() if rid not in active})
    count, total = len(pages), sum(pages.values())
    need = [state_bytes(stage, count, total) for stage in range(2)]
    missing = [[dict(bytes=max(0, need[s]-c.bytes),
                     pages=max(0, total-c.pages) if c.pages is not None else 0)
                for c in cards] for s, cards in enumerate(limits)]
    free_bytes = [min(c.bytes for c in cards) for cards in limits]
    gap = max(m["pages"] for stage in missing for m in stage)

    def fits(removed, freed):
        return (count-removed <= 128 and freed >= gap
                and all(state_bytes(s, count-removed, total-freed) <= free_bytes[s]
                        for s in range(2)))

    victims = ()
    if count > 128:
        # A full request table makes the 129th wait, independent of KV.
        action = "defer"
    elif fits(0, 0):
        action = "admit"
    else:
        candidates = [(pages[rid], rid) for rid in set(releasable).intersection(active)
                      if rid not in blocks and active[rid].pending is None]
        victims = _victims(candidates, fits)
        action = "release" if victims else "defer"
    return dict(action=action, victims=victims, pages=total, requests=count,
                required_bytes=need, missing=missing)


def choose(active, decode, prompts, limits, times, *, row_limit=8192):
    """G4 for a fixed set of decode IDs and ordered {ID: remaining rows}.

    times maps effective N to measured whole-batch ms for the same workload.
    Find room for the largest prefix without eviction, then use only measured
    feasible points. A short tail with no curve point simply fills what fits.
    """
    blocks = dict.fromkeys(decode, 1)
    d = len(blocks)
    if (d != len(decode) or not blocks.keys() <= active.keys() or blocks.keys() & prompts.keys()
            or not d <= row_limit <= 8192):
        raise ValueError("invalid decode set or row limit")
    base = forecast(active, blocks, limits)
    n = d
    if base["action"] == "admit":
        for rid, remaining in prompts.items():
            history = active[rid].committed if rid in active else 0
            if not 0 < remaining <= CONTEXT-history:
                raise ValueError("prompt exceeds context or is empty")
            if n == row_limit or len(blocks) == 64:
                break
            lo, hi = 0, min(remaining, row_limit-n)
            while lo < hi:
                mid = (lo+hi+1)//2
                if forecast(active, blocks | {rid: mid}, limits)["action"] == "admit":
                    lo = mid
                else:
                    hi = mid-1
            if lo:
                blocks[rid] = lo
                n += lo
            if lo < remaining:
                break
    feasible = {size: ms for size, ms in times.items() if d < size <= n}
    curve = knee(feasible) if feasible else None
    target = curve["n"] if curve else n
    selected = {}
    left = target
    for rid, size in blocks.items():
        if left:
            selected[rid] = min(left, size)
            left -= selected[rid]
    plan = forecast(active, selected, limits)
    graph = None
    if not target:
        plan["action"] = "defer" if prompts else "idle"
    elif plan["action"] == "admit":
        graph = next(b for b in (DECODE if target == d else PREFILL) if b >= target)
    return dict(d=d, n=target, max_rows=n, blocks=selected, graph=graph, plan=plan,
                curve=curve, queue_depth=len(prompts), remaining=sum(prompts.values()))
