"""CPU oracle for the device queue. This does not launch or select device graphs."""
from dataclasses import dataclass, replace
from heapq import heappop, heappush
from operator import index

from .admission import PAGE, _victims, choose, forecast, state_bytes
from .budget import V
from .protocol import Batch, CONTEXT, Progress, Request


@dataclass(frozen=True)
class Dispatch:
    batch: Batch
    tokens: tuple[int, ...]  # packed, effective rows only
    rebuilding: tuple[int, ...]  # request IDs, with no samples due


@dataclass(frozen=True)
class Release:
    epoch: int
    owners: tuple[tuple[int, int], ...]  # request ID, generation


class Scheduler:
    """Deterministic two-batch scheduler for replay and differential checks.

    Enqueue original token sequences. Call next_batch with a curve for the
    current composition and any completed feedback. A None result leaves
    decision available to distinguish idle, backpressure and page pressure.
    Page IDs describe one logical pool whose limits cover all eight ranks.
    """

    def __init__(self, limits, *, eos=(154820, 154827, 154829)):
        self.limits = limits
        self.eos = frozenset(eos)
        self.active: dict[int, Progress] = {}
        self.waiting: dict[int, Progress] = {}
        self.flights: dict[int, Dispatch] = {}
        self.delivered = []  # (request ID, generation, token)
        self.decision = None
        self.release = None
        self._confirmed = set()
        self._epoch = self._batch = self._pages = 0
        self._free = []
        self._generations = {}
        self._tokens = {}
        self._stop = {}

    def enqueue(self, rid, tokens, *, generation=None, max_new_tokens=CONTEXT):
        previous = self._generations.get(rid, 0)
        generation = previous + 1 if generation is None else generation
        if (rid in self._tokens or type(rid) is not int or not 0 <= rid < 2**64
                or type(generation) is not int or not 0 <= generation < 2**64
                or (rid in self._generations and generation <= previous)):
            raise ValueError("occupied, invalid or stale request")
        if not 1 <= len(tokens) <= CONTEXT or type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("invalid prompt or output length")
        values = list(map(index, tokens))
        if any(not 0 <= t < V for t in values):
            raise ValueError("token outside vocabulary")
        self._generations[rid] = generation
        self._tokens[rid] = values
        self._stop[rid] = len(values) + max_new_tokens
        self.waiting[rid] = Progress(generation, 0, prompt_offset=0)

    def _grow(self, pages, end):
        result = list(pages)
        while len(result) * PAGE < end:
            if self._free:
                result.append(heappop(self._free))
            else:
                result.append(self._pages)
                self._pages += 1
        return tuple(result)

    def _free_owner(self, rid):
        p = self.active.pop(rid)
        for page in p.pages:
            heappush(self._free, page)
        return p

    def commit(self, feedback):
        flight = self.flights.get(feedback.batch_id)
        if flight is None:
            raise ValueError("stale or duplicate batch")
        feedback.validate(flight.batch)  # check every request before mutating any owner
        for c in feedback.commits:
            rid = c.request_id
            p = self.active[rid]
            if c.token is not None:
                self._tokens[rid].append(c.token)
                self.delivered.append((rid, c.generation, c.token))
            if c.finished or c.token in self.eos or len(self._tokens[rid]) >= self._stop[rid]:
                self._free_owner(rid)
                del self._tokens[rid], self._stop[rid]
                continue
            # A rebuilt prefix already has its prompt progress and next
            # sampled token. The acknowledgment only advances reconstruction.
            if p.rebuild_to is not None:
                target = None if c.position == p.rebuild_to else p.rebuild_to
                p = replace(p, rebuild_to=target)
            else:
                p = replace(p, token=c.token, prompt_offset=None if c.token is not None else c.position)
            del self.active[rid]
            self.active[rid] = replace(p, pending=None, committed=c.position)
        del self.flights[feedback.batch_id]

    def _pressure(self, blocks, ready):
        # The resident controller waits for every in-flight batch before
        # proposing a release, even when another ready owner could be evicted.
        plan = forecast(self.active, blocks, self.limits,
                        releasable=() if self.flights else ready)
        if plan["action"] == "defer" and len(blocks) > 1 and not self.flights:
            # Selected decodes may also be suspended. Their next pages
            # contribute to demand, but only allocated pages can be freed.
            candidates = [(len(p.pages), i) for i, p in ready.items() if p.pages]

            def fits(removed, freed):
                pages = plan["pages"] - freed
                owners = plan["requests"] - removed
                for stage, cards in enumerate(self.limits):
                    size = state_bytes(stage, owners, pages)
                    if any(size > card.bytes or (card.pages is not None and pages > card.pages)
                           for card in cards):
                        return False
                return True

            victims = _victims(candidates, fits)
            if victims and set(blocks) - set(victims):
                plan.update(action="release", victims=victims)
        if plan["action"] == "release":
            self._epoch += 1
            owners = tuple((rid, self.active[rid].generation) for rid in plan["victims"])
            self.release = Release(self._epoch, owners)
        self.decision["plan"] = plan

    def confirm_release(self, epoch, stage):
        if (self.release is None or epoch != self.release.epoch
                or stage not in (0, 1) or stage in self._confirmed):
            raise ValueError("stale or duplicate release acknowledgment")
        self._confirmed.add(stage)
        if len(self._confirmed) < 2:
            return
        for rid, _ in self.release.owners:
            p = self._free_owner(rid)
            self.waiting[rid] = replace(p, committed=0, pages=(), rebuild_to=p.rebuild_to or p.committed)
        self._confirmed.clear()
        self.release = None

    def next_batch(self, feedback=(), *, times=None, row_limit=8192):
        for f in feedback:
            self.commit(f)
        if self.release is not None or len(self.flights) == 2:
            self.decision = dict(plan=dict(action="await_release" if self.release else "backpressure"))
            return None
        ready = {i: p for i, p in self.active.items() if p.pending is None}
        decode = [i for i, p in ready.items() if p.prompt_offset is None and p.rebuild_to is None]
        decode = decode[:min(64, row_limit)]
        prompts = {i: (p.rebuild_to or len(self._tokens[i])) - p.committed
                   for i, p in (ready | self.waiting).items()
                   if p.prompt_offset is not None or p.rebuild_to is not None}
        self.decision = choose(self.active, decode, prompts, self.limits, times or {},
                               row_limit=row_limit)
        if self.decision["graph"] is None:
            if decode:
                self._pressure(dict.fromkeys(decode, 1), ready)
            elif row_limit and prompts and next(iter(prompts)) in ready:
                self._pressure({next(iter(prompts)): 1}, ready)
            return None

        requests, ids, rebuild = [], [], []
        for rid, count in self.decision["blocks"].items():
            p = self.active.get(rid) or self.waiting[rid]
            end = p.committed + count
            pages = self._grow(p.pages, end)
            if p.rebuild_to is not None:
                rebuild.append(rid)
            d = rid in decode
            last = not d and p.rebuild_to is None and end == len(self._tokens[rid])
            requests.append(Request(rid, p.generation, p.committed, count, d, last,
                                    0 if d else p.committed, pages))
            ids.extend(self._tokens[rid][p.committed:end])
            self.waiting.pop(rid, None)
            self.active[rid] = replace(p, pending=end, pages=pages)

        batch = Batch(self._batch, requests, graph=self.decision["graph"])
        self._batch += 1
        flight = Dispatch(batch, tuple(ids), tuple(rebuild))
        self.flights[batch.batch_id] = flight
        return flight
