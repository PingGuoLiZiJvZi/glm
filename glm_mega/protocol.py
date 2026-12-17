"""CPU contracts and local peer replay. No device synchronization is implied."""
from dataclasses import dataclass, replace
from operator import index
from struct import Struct

import torch

from .budget import DECODE, PREFILL, V

CONTEXT = 1 << 20
ROW_BYTES = 41040


def _uint(value, limit=1 << 64):
    if type(value) is not int or not 0 <= value < limit:
        raise ValueError(f"invalid unsigned integer {value!r} (limit {limit})")


@dataclass(frozen=True)
class Request:
    """history counts all committed positions, offset indexes the current prompt.

    pages maps logical pages to stage-local page IDs. Empty means the snapshot
    has no physical allocation (for example, the CPU layer reference).
    """
    request_id: int
    generation: int
    history: int
    length: int
    decode: bool
    last: bool
    offset: int = 0
    pages: tuple[int, ...] = ()

    def __post_init__(self):
        _uint(self.request_id)
        _uint(self.generation)
        _uint(self.history, CONTEXT)
        _uint(self.length, PREFILL[-1] + 1)
        _uint(self.offset, self.history + 1)
        if type(self.decode) is not bool or type(self.last) is not bool:
            raise ValueError("decode and last must be booleans")
        if not self.length or self.end > CONTEXT:
            raise ValueError("empty chunk or context overflow")
        if self.decode and (not self.history or self.length != 1 or self.offset):
            raise ValueError("decode needs history and one row")
        if self.end == CONTEXT and not (self.decode or self.last):
            raise ValueError("unfinished prompt would overflow the context")
        object.__setattr__(self, "pages", tuple(self.pages))
        for page in self.pages:
            _uint(page)
        if len(set(self.pages)) != len(self.pages):
            raise ValueError("duplicate page")

    @property
    def end(self):
        return self.history + self.length

    @property
    def sample(self):
        return (self.decode or self.last) and self.end < CONTEXT


@dataclass(frozen=True)
class Batch:
    """row_map[packed row] is its index in the concatenated request chunks.

    Padding follows the valid rows. Sampling follows request order, even for
    permuted packed rows. Waiting requests never enter this descriptor.
    """
    batch_id: int
    requests: tuple[Request, ...]
    row_map: tuple[int, ...] = ()
    graph: int = 0

    def __post_init__(self):
        _uint(self.batch_id)
        object.__setattr__(self, "requests", tuple(self.requests))
        if not 1 <= len(self.requests) <= 64 or self.n > PREFILL[-1]:
            raise ValueError("invalid batch size")
        if len({r.request_id for r in self.requests}) != len(self.requests):
            raise ValueError("duplicate request")
        graphs = DECODE if self.mode == "decode" else PREFILL
        expected = next(g for g in graphs if g >= self.n)
        _uint(self.graph)
        if self.graph and self.graph != expected:
            raise ValueError(f"expected graph {expected}, got {self.graph}")
        object.__setattr__(self, "graph", expected)
        rows = tuple(self.row_map) or tuple(range(self.n))
        if any(type(i) is not int for i in rows) or sorted(rows) != list(range(self.n)):
            raise ValueError("row_map must permute the effective rows")
        object.__setattr__(self, "row_map", rows)

    @staticmethod
    def agree(ranks):
        if len(ranks) != 4 or any(r != ranks[0] for r in ranks):
            raise ValueError("four identical rank descriptors required")
        return ranks[0]

    @property
    def n(self):
        return sum(r.length for r in self.requests)

    @property
    def y(self):
        return sum(r.sample for r in self.requests)

    @property
    def mode(self):
        d = sum(r.decode for r in self.requests)
        return "decode" if d == len(self.requests) else ("mixed" if d else "prefill")

    @property
    def mask(self):
        return (True,) * self.n + (False,) * (self.graph - self.n)

    @property
    def sample_rows(self):
        inverse = {src: dst for dst, src in enumerate(self.row_map)}
        rows, start = [], 0
        for r in self.requests:
            start += r.length
            if r.sample:
                rows.append(inverse[start - 1])
        return tuple(rows)


_FIELDS = (
    ("hidden", torch.bfloat16, (4096,)),
    ("residual", torch.bfloat16, (4, 4096)),
    ("post", torch.float32, (4, 1)),
    ("comb", torch.float32, (4, 4)),
)


@dataclass(frozen=True)
class Boundary:
    """FFN output at layer 23, before the deferred mHC post.

    Each rank transmits one contiguous quarter of each flattened tensor,
    concatenated in field order. No transport alignment bytes are included.
    """
    hidden: torch.Tensor
    residual: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor

    def __post_init__(self):
        n = len(self.hidden)
        if not 1 <= n <= PREFILL[-1]:
            raise ValueError("invalid boundary length")
        for name, dtype, shape in _FIELDS:
            t = getattr(self, name)
            if t.dtype != dtype or t.shape != (n, *shape) or t.device != self.hidden.device:
                raise ValueError(f"invalid boundary tensor {name}")

    def pack(self):
        fields = [getattr(self, name).contiguous().view(4, -1).view(torch.uint8)
                  for name, _, _ in _FIELDS]
        return torch.cat(fields, dim=1).unbind()

    @staticmethod
    def check_parts(parts, n):
        if not 1 <= n <= PREFILL[-1] or len(parts) != 4 or any(
            p.dtype != torch.uint8 or p.shape != (n * ROW_BYTES // 4,)
            or p.device != parts[0].device for p in parts
        ):
            raise ValueError("invalid boundary shards")

    @classmethod
    def unpack(cls, parts):
        if not parts:
            raise ValueError("missing boundary")
        n = parts[0].numel() * 4 // ROW_BYTES
        cls.check_parts(parts, n)
        fields, start = [], 0
        for _, dtype, shape in _FIELDS:
            stop = start + n * torch.Size(shape).numel() * dtype.itemsize // 4
            data = torch.cat([p[start:stop] for p in parts])
            fields.append(data.view(dtype).view(n, *shape))
            start = stop
        return cls(*fields)


# Control records are separate from the 4*Y sample payload.
_HEADER = Struct("<QH")
_ENTRY = Struct("<QQIB")
_ID = Struct("<I")


@dataclass(frozen=True)
class Commit:
    request_id: int
    generation: int
    position: int
    finished: bool
    token: int | None


@dataclass(frozen=True)
class Feedback:
    batch_id: int
    commits: tuple[Commit, ...]

    @classmethod
    def from_samples(cls, batch, tokens, finished=()):
        tokens = tuple(map(index, tokens))
        finished = set(finished)
        if len(tokens) != batch.y or finished - {r.request_id for r in batch.requests}:
            raise ValueError("incorrect sample count or unknown finished request")
        it = iter(tokens)
        commits = []
        for r in batch.requests:
            token = next(it) if r.sample else None
            done = r.request_id in finished or r.end + int(r.sample) == CONTEXT
            commits.append(Commit(r.request_id, r.generation, r.end, done, token))
        result = cls(batch.batch_id, tuple(commits))
        result.validate(batch)
        return result

    def validate(self, batch):
        if self.batch_id != batch.batch_id or len(self.commits) != len(batch.requests):
            raise ValueError("feedback belongs to a different batch")
        for c, r in zip(self.commits, batch.requests):
            if (c.request_id, c.generation, c.position) != (r.request_id, r.generation, r.end):
                raise ValueError("wrong request, generation or commit position")
            if r.sample:
                _uint(c.token, V)
            elif c.token is not None or (c.finished and not r.last and not r.decode):
                raise ValueError("unexpected sample or early completion")
            if type(c.finished) is not bool or (r.end + int(r.sample) == CONTEXT and not c.finished):
                raise ValueError("invalid completion flag")

    def pack(self):
        ctrl = _HEADER.pack(self.batch_id, len(self.commits))
        ctrl += b"".join(_ENTRY.pack(c.request_id, c.generation, c.position, c.finished)
                         for c in self.commits)
        return ctrl, b"".join(_ID.pack(c.token) for c in self.commits if c.token is not None)

    @classmethod
    def unpack(cls, batch, control, samples):
        if len(control) != _HEADER.size + len(batch.requests) * _ENTRY.size or len(samples) != 4 * batch.y:
            raise ValueError("invalid feedback length")
        batch_id, count = _HEADER.unpack_from(control)
        if count != len(batch.requests):
            raise ValueError("invalid feedback count")
        ids = _ID.iter_unpack(samples)
        commits = []
        for r, (rid, gen, pos, done) in zip(batch.requests, _ENTRY.iter_unpack(control[_HEADER.size:])):
            if done > 1:
                raise ValueError("invalid feedback status")
            commits.append(Commit(rid, gen, pos, bool(done), next(ids)[0] if r.sample else None))
        result = cls(batch_id, tuple(commits))
        result.validate(batch)
        return result


@dataclass(frozen=True)
class Progress:
    generation: int
    committed: int
    pages: tuple[int, ...] = ()
    pending: int | None = None
    rebuild_to: int | None = None
    token: int | None = None
    prompt_offset: int | None = None  # None means the next step must decode


@dataclass
class _Flight:
    batch: Batch
    parts: tuple[torch.Tensor, ...] | None = None
    consumed: bool = False


class Replay:
    """Single-threaded local peer. All tensor IO/snapshot restoration is external.

    PP0 publishes newly packed data. PP1 can instead publish preloaded reference
    or verified PP0 shards before starting its clock. publish transfers ownership
    through receive, and the batch slot stays reserved until ack.
    """
    def __init__(self, requests=()):
        self.active: dict[int, Progress] = {}
        self.waiting: dict[int, Progress] = {}
        self._generation: dict[int, int] = {}
        self._flights: dict[int, _Flight] = {}
        self._last_batch = -1
        for r in requests:
            self.enqueue(r)

    def enqueue(self, r):
        rid = r.request_id
        if rid in self.active or rid in self.waiting or r.generation <= self._generation.get(rid, -1):
            raise ValueError("occupied or stale request")
        self._generation[rid] = r.generation
        self.waiting[rid] = Progress(r.generation, r.history,
                                     prompt_offset=None if r.decode else r.offset)

    def reserve(self, batch):
        if batch.batch_id <= self._last_batch:
            raise ValueError("batch IDs must increase")
        if len(self._flights) == 2:
            raise BlockingIOError("both pipeline slots in flight")
        updates = {}
        for r in batch.requests:
            p = self.active.get(r.request_id) or self.waiting[r.request_id]
            if p.pending is not None or p.rebuild_to is not None:
                raise BlockingIOError("request in flight or awaiting reconstruction")
            if (r.generation, r.history) != (p.generation, p.committed):
                raise ValueError("incorrect generation or history")
            if p.prompt_offset != (None if r.decode else r.offset):
                raise ValueError("incorrect chunk offset or premature decode")
            if r.pages[:len(p.pages)] != p.pages:
                raise ValueError("committed page mapping changed")
            updates[r.request_id] = replace(p, pages=r.pages, pending=r.end)
        reserved = self.active | updates
        if len(reserved) > 128:
            raise BlockingIOError("pipeline at request capacity")
        pages = [page for p in reserved.values() for page in p.pages]
        if len(pages) != len(set(pages)):
            raise ValueError("page already owned")
        for rid in updates:
            self.waiting.pop(rid, None)
        self.active.update(updates)
        self._last_batch = batch.batch_id
        self._flights[batch.batch_id] = _Flight(batch)

    def publish(self, batch, parts):
        slot = self._flights[batch.batch_id]
        if slot.batch != batch or slot.parts is not None or slot.consumed:
            raise RuntimeError("mismatched or already published slot")
        Boundary.check_parts(parts, batch.n)
        slot.parts = tuple(parts)

    def receive(self, batch):
        slot = self._flights[batch.batch_id]
        if slot.batch != batch or slot.parts is None:
            raise RuntimeError("mismatched, unpublished or consumed slot")
        boundary = Boundary.unpack(slot.parts)
        slot.parts = None
        slot.consumed = True
        return boundary

    def ack(self, feedback):
        slot = self._flights.get(feedback.batch_id)
        if not slot or not slot.consumed:
            raise RuntimeError("stale, premature or duplicate feedback")
        feedback.validate(slot.batch)
        for c, r in zip(feedback.commits, slot.batch.requests):
            p = self.active[c.request_id]
            if c.finished:
                del self.active[c.request_id]
            else:
                offset = None if r.sample else r.offset + r.length
                self.active[c.request_id] = replace(p, committed=c.position, pending=None,
                                                    token=c.token, prompt_offset=offset)
        del self._flights[feedback.batch_id]

    def suspend(self, rid, generation):
        """Called only after both sides confirm release of the owner's pages."""
        p = self.active[rid]
        if p.generation != generation or p.pending is not None:
            raise RuntimeError("stale or in-flight release")
        self.waiting[rid] = replace(p, pages=(), rebuild_to=p.committed)
        del self.active[rid]

    def restored(self, rid, generation, position):
        """Confirm external reconstruction without issuing another token."""
        p = self.waiting[rid]
        if p.rebuild_to is None or (generation, position) != (p.generation, p.rebuild_to):
            raise ValueError("incorrect reconstruction")
        self.waiting[rid] = replace(p, rebuild_to=None)
