"""Single-process ACL resources. The only launch is the mixed AIC/AIV entry."""
import ctypes as c
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from .budget import DECODE, PREFILL
from .device import mapping, check, available


def address(value):
    return c.c_void_p(value)


class Rank:
    def __init__(self, acl, library, rank, physical, stack, *, logical=None):
        self.acl, self.library, self.rank = acl, library, rank
        self.logical = rank if logical is None else logical
        self.physical = physical
        self.select()
        stack.callback(check_call, acl.aclrtResetDevice, self.logical)
        self.stream = c.c_void_p()
        check(acl.aclrtCreateStream(c.byref(self.stream)))
        stack.callback(self.cleanup)
        self.free, self.total = available(acl)
        self.memory = []
        self.peers = []

    def select(self):
        check(self.acl.aclrtSetDevice(self.logical))

    def enable(self, other):
        self.select()
        allowed = c.c_int32()
        check(self.acl.aclrtDeviceCanAccessPeer(c.byref(allowed), self.logical, other.logical))
        if not allowed.value:
            raise RuntimeError(f"no peer access {self.physical} -> {other.physical}")
        check(self.acl.aclrtDeviceEnablePeerAccess(other.logical, 0))
        self.peers.append(other.logical)

    def alloc(self, size, *, peer=False, zero=False):
        if size <= 0:
            raise ValueError("empty allocation")
        self.select()
        p = c.c_void_p()
        size = c.c_size_t((size+511)//512*512)
        check(self.acl.aclrtMalloc(c.byref(p), size, 3 if peer else 0))
        self.memory.append((p.value, size.value))
        if zero:
            check(self.acl.aclrtMemset(p, size, 0, size))
        return p.value

    def put(self, data, dest=None):
        if data.device.type != "cpu":
            raise ValueError("expected a CPU source")
        self.select()
        data = data.contiguous()
        dst = dest if dest is not None else self.alloc(data.nbytes)
        size = c.c_size_t(data.nbytes)
        check(self.acl.aclrtMemcpy(address(dst), size, address(data.data_ptr()), size, 1))
        return dst

    def get(self, src, shape, dtype=torch.bfloat16):
        self.select()
        data = torch.empty(shape, dtype=dtype)
        size = c.c_size_t(data.nbytes)
        check(self.acl.aclrtMemcpy(address(data.data_ptr()), size, address(src), size, 2))
        return data

    def sync(self):
        self.select()
        check(self.acl.aclrtSynchronizeStream(self.stream))

    def cleanup(self):
        self.select()
        check(self.acl.aclrtDestroyStream(self.stream))
        for ptr, _ in reversed(self.memory):
            check(self.acl.aclrtFree(address(ptr)))

    def disconnect(self):
        self.select()
        for rank in self.peers:
            check(self.acl.aclrtDeviceDisablePeerAccess(rank))


def check_call(fn, *args):
    check(fn(*args))


@contextmanager
def devices(library="build/libglm_mega.so", *, joint=False):
    with ExitStack() as stack:
        acl = c.CDLL("libascendcl.so", mode=c.RTLD_GLOBAL)
        lib = c.CDLL(str(Path(library).resolve(strict=True)))
        lib.launch.argtypes = [c.c_void_p, c.c_void_p, c.c_void_p, c.c_uint32]
        check(acl.aclInit(None))
        stack.callback(check_call, acl.aclFinalize)
        actual = mapping(acl, joint=True) if joint else mapping(acl)
        ranks = [Rank(acl, lib, i % 4, p, stack, logical=i) for i,p in enumerate(actual)]
        for dev in ranks:
            stack.callback(dev.disconnect)
            for other in ranks:
                if other != dev and dev.logical // 4 == other.logical // 4:
                    dev.enable(other)
        for dev in ranks:
            stack.callback(dev.sync)
        yield ranks


class Program:
    def __init__(self, dev):
        self.dev = dev
        self.ops, self.labels = [], []
        self.tables = {}
        self.records = []

    def add(self, name, code, *args):
        if len(args)>31:
            raise ValueError("operation is too long")
        self.labels.append(name)
        self.ops.append([code, *args, *([0]*(31-len(args)))])

    def freeze(self, graphs):
        ptr = self.dev.put(torch.tensor(self.ops, dtype=torch.int64))
        table = []
        for size in DECODE+PREFILL:
            table.append([ptr, len(self.ops), size, 0] if size in graphs else [0]*4)
        self.plan = self.dev.put(torch.tensor(table, dtype=torch.int64))

    def bind(self, batches):
        items = []
        self.records = []
        for batch in batches:
            if batch.row_map != tuple(range(batch.n)):
                raise ValueError("isolation inputs must be in request order")
            offset, rows = 0, []
            for i, r in enumerate(batch.requests):
                rows.append([offset, r.length, r.history, i, r.decode, r.last, r.offset, 0])
                offset += r.length
            req = self.dev.put(torch.tensor(rows, dtype=torch.int32))
            trace = self.dev.alloc(8*(3+len(self.ops)), zero=True)
            items.append([req, len(rows), trace, *([0]*13)])
            self.records.append((batch, trace))
        self.queue = self.dev.put(torch.tensor(items, dtype=torch.int64))

    def launch(self):
        self.dev.select()
        check(self.dev.library.launch(self.dev.stream, self.plan, self.queue, len(self.records)))

    def report(self):
        for batch, ptr in self.records:
            start, index, n, *ticks = self.dev.get(ptr, 3+len(self.ops), torch.int64).tolist()
            if (n != batch.n or (DECODE+PREFILL)[index] != batch.graph or
                    not start or not all(b >= a for a,b in zip([start]+ticks,ticks))):
                raise RuntimeError(f"invalid device trace rank={self.dev.rank} {start} {index} {n} {ticks}")
            yield dict(physical=self.dev.physical, batch_id=batch.batch_id, graph=batch.graph,
                       n=n, start=start, end=ticks[-1],
                       ticks=dict(zip(self.labels, [b-a for a,b in zip([start]+ticks,ticks)])))


def execute(programs):
    for program in programs:
        program.launch()
    for program in programs:
        program.dev.sync()
    return [list(program.report()) for program in programs]
