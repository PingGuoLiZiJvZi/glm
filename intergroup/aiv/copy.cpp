#include "kernel_operator.h"

using namespace AscendC;

extern "C" __global__ __aicore__ void glm_relay_copy_aiv(GM_ADDR dst, GM_ADDR src, uint64_t bytes) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    constexpr uint32_t tileBytes = 64 * 1024;
    const uint32_t cores = GetBlockNum();
    const uint32_t id = GetBlockIdx();

    // Balance contiguous pages for large transfers and 32-byte units for short ones.
    const uint32_t shift = bytes >= 4096U * cores ? 12 : 5;
    const uint64_t units = ((bytes - 1) >> shift) + 1;
    const uint64_t perCore = units / cores;
    const uint32_t extra = units - perCore * cores;
    const uint64_t count = perCore + (id < extra);
    if (!count) return;
    const uint64_t first = perCore * id + (id < extra ? id : extra);
    const uint64_t start = first << shift;
    const uint64_t end = first + count == units ? bytes : (first + count) << shift;

    for (uint64_t offset = start; offset < end; offset += tileBytes) {
        const uint64_t remaining = end - offset;
        const uint32_t size = remaining < tileBytes ? static_cast<uint32_t>(remaining) : tileBytes;
        const uint32_t slot = ((offset - start) / tileBytes) & 1;
        LocalTensor<uint16_t> tile(TPosition::VECCALC, slot * tileBytes, tileBytes / 2);
        GlobalTensor<uint16_t> in, out;
        in.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(src + offset));
        out.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t *>(dst + offset));

        // Reuse a slot only after its previous store has drained.
        if (offset - start >= 2 * tileBytes) WaitFlag<HardEvent::MTE3_MTE2>(slot);
        DataCopy(tile, in, size / 2);
        SetFlag<HardEvent::MTE2_MTE3>(slot);
        WaitFlag<HardEvent::MTE2_MTE3>(slot);
        DataCopy(out, tile, size / 2);
        if (remaining > 2 * tileBytes) SetFlag<HardEvent::MTE3_MTE2>(slot);
    }
    PipeBarrier<PIPE_ALL>();
}

#include "queue.h"
extern "C" __global__ __aicore__ void glm_relay_queue(GM_ADDR src, GM_ADDR dst, GM_ADDR tx,
    GM_ADDR rx, GM_ADDR status, uint32_t bytes, uint32_t gen, uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    pp2::run(src,dst,tx,rx,status,bytes,gen,mode);
}
