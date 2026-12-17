"""Single-NPU, four logical ranks. Isolate op 27 without model weights."""
import os

import torch

from .protocol import Batch, Boundary, Request, ROW_BYTES
from .runtime import Program, devices, execute
from .snapshot import compare

GUARD = 64


def _inputs(batch):
    # Keep padding allocated and distinct, but only pack the real rows.
    size = batch.graph
    rng = torch.Generator().manual_seed(5327 + batch.n)

    def bf(*shape):
        # Nonnegative finite BF16 bit patterns, including subnormals.
        bits = torch.randint(0, 0x7f80, (size, *shape), dtype=torch.int16, generator=rng)
        return bits.view(torch.bfloat16)

    hidden, residual = bf(4096), bf(4, 4096)
    hidden[0, 0] = -0.
    residual[batch.n-1, -1, -1] = -2.
    post = (torch.arange(size*4, dtype=torch.float32) + .125).view(size, 4, 1)
    comb = (-torch.arange(size*16, dtype=torch.float32) - .25).view(size, 4, 4)
    return hidden, residual, post, comb


def _metadata(dev, ptr, fields, rank, n):
    # Direct typed readback at the seam, independent of Boundary.pack().
    post = ptr + n*10240
    comb = post + n*4
    if not comb % 32:
        raise ValueError("expected an unaligned comb address")
    for name, field, address in (("post", fields.post, post), ("comb", fields.comb, comb)):
        expected = field.view(4, -1)[rank]
        actual = dev.get(address, expected.shape, torch.float32)
        compare(n, 23, f"rank{rank}.{name}", expected, actual)


def run(dev, n):
    req = Request(0, 1, 4096 if n == 1 else 0, n, n == 1, n != 1)
    batch = Batch(n, (req,))
    source = _inputs(batch)
    inputs = tuple(map(dev.put, source))
    fields = Boundary(*(t[:n] for t in source))
    shards = fields.pack()
    length = ROW_BYTES*n//4
    buffer = torch.empty(2*GUARD + ROW_BYTES*batch.graph//4, dtype=torch.uint8)
    end = GUARD+length
    program = Program(dev)
    outputs = []
    for rank, shard in enumerate(shards):
        buffer[:GUARD].fill_(0xa0+rank)
        # A skipped store differs at every untouched payload byte.
        torch.bitwise_not(shard, out=buffer[GUARD:end])
        buffer[end:].fill_(0x50+rank)
        dst = dev.put(buffer)
        outputs.append(dst)
        program.add(f"publish.{rank}", 27, *inputs, dst+GUARD, rank)
    program.freeze([batch.graph])
    program.bind([batch])
    execute([program])
    for rank, (ptr, shard) in enumerate(zip(outputs, shards)):
        raw = dev.get(ptr, buffer.shape, buffer.dtype)
        compare(n, 23, f"rank{rank}.prefix", buffer[:GUARD].fill_(0xa0+rank), raw[:GUARD])
        compare(n, 23, f"rank{rank}.payload", shard, raw[GUARD:end])
        compare(n, 23, f"rank{rank}.suffix", buffer[end:].fill_(0x50+rank), raw[end:])
        if n % 8:
            _metadata(dev, ptr+GUARD, fields, rank, n)
    print("op 27 exact bytes and guards", 4*length, "N", n, "graph", batch.graph, flush=True)


def main():
    if os.environ.get("GLM_PHYSICAL", "").split() != ["8"]:
        raise RuntimeError("single development card required")
    with devices() as (dev,):
        for n in (1, 21, 4096, 8192):
            run(dev, n)


if __name__ == "__main__":
    main()
