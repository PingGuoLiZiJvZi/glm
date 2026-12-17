#pragma once
#include "common.h"

namespace glm {
// op31: BF16 Q[16*rows,512] @ paged BF16 K^T -> FP32 [16*rows,rows].
// The dispatcher selects one fresh request, optionally after a decode prefix.
// Each diagonal panel ends at a multiple of 16. Scale and mask on the AIV.
FUNC void qk(Op op, U rows, IP req, U prefix) {
    constexpr U M = 128, PAGE = 128, D = 512, BK = 128, C0 = 16;
    constexpr U STEPS = D / BK, SLOT = M * BK;
    IP table = (IP)op[3];
    // The AIV publishes both the slot and the validated page map. Both
    // scalar reads must observe the current round, even after slot reuse.
    dcci(table, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    IP pages = table + L(req[3])*op[4];
    auto query = gm((Ptr)op[1]+prefix*16*D), keys = gm((Ptr)op[2]);
    auto scores = gm((FP)op[5]);
    LocalTensor<BF> a(TPosition::A1, 0, STEPS * SLOT);
    LocalTensor<BF> b(TPosition::B1, STEPS * SLOT * sizeof(BF), STEPS * SLOT);
    LocalTensor<BF> a0(TPosition::A2, 0, 2 * SLOT);
    LocalTensor<BF> b0(TPosition::B2, 0, 2 * SLOT);
    LocalTensor<float> c0(TPosition::CO1, 0, M * PAGE);

    for (U s = 0; s < STEPS; ++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    const U stripe = op[26] ? op[26] : 512;
    const U begin=op[27], end=rows>2048 && begin+stripe<rows ? begin+stripe : rows;
    U job = GetBlockIdx();
    for (U block = begin/PAGE; block*PAGE < end; ++block) {
        // A query stripe can start and end inside a physical key page.
        const U lo = block*PAGE < begin ? (begin-block*PAGE)/8 : 0;
        const U hi = (block+1)*PAGE > end ? (end-block*PAGE)/8 : PAGE/8;
        const U groups = hi-lo;
        const U count = (block+1)*groups;
        for (; job < count; job += AIC) {
            const U panel = job/groups, group = lo+job%groups;
            const U row = (block*16+group)*M;
            const U width = panel == block ? (group/2+1)*16 : PAGE;
            const L base = L(pages[panel])*PAGE*D;
            Nd2NzParams nd{};
            nd.ndNum = 1;
            nd.dValue = BK;
            nd.srcDValue = D;
            nd.dstNzNStride = nd.dstNzMatrixStride = 1;
            for (U s = 0; s < STEPS; ++s) {
                WaitFlag<HardEvent::MTE1_MTE2>(s);
                nd.nValue = nd.dstNzC0Stride = M;
                DataCopy(a[s*SLOT], query[row*D+s*BK], nd);
                nd.nValue = nd.dstNzC0Stride = width;
                DataCopy(b[s*SLOT], keys[base+s*BK], nd);
                SetFlag<HardEvent::MTE2_MTE1>(s);
            }

            LoadData2DParams ap{}, bp{};
            ap.repeatTimes = BK / C0;
            ap.srcStride = M / 16;
            bp.repeatTimes = width * BK / (16 * C0);
            bp.srcStride = 1;
            for (U s = 0; s < STEPS; ++s) {
                const U h = s % 2;
                WaitFlag<HardEvent::M_MTE1>(h);
                WaitFlag<HardEvent::MTE2_MTE1>(s);
                for (U r = 0; r < M; r += 16)
                    LoadData(a0[h*SLOT+r*BK], a[s*SLOT+r*C0], ap);
                LoadData(b0[h*SLOT], b[s*SLOT], bp);
                SetFlag<HardEvent::MTE1_MTE2>(s);
                SetFlag<HardEvent::MTE1_M>(h);

                MmadParams mm{};
                mm.m = M;
                mm.n = width;
                mm.k = BK;
                mm.cmatrixInitVal = s == 0;
                WaitFlag<HardEvent::MTE1_M>(h);
                if (s == 0) WaitFlag<HardEvent::FIX_M>(0);
                Mmad(c0, a0[h*SLOT], b0[h*SLOT], mm);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(h);
            }
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            FixpipeParamsV220 fix(width, M, M, rows, false);
            Fixpipe<float, float, CFG_ROW_MAJOR>(scores[(row-begin*16)*rows+panel*PAGE], c0, fix);
            SetFlag<HardEvent::FIX_M>(0);
        }
        // Carry the same round-robin sequence across triangular strips.
        job -= count;
    }
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    for (U s = 0; s < STEPS; ++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
}
}
