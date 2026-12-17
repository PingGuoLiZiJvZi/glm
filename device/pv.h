#pragma once
#include "common.h"

namespace glm {
// Experimental op30: FP32 P[16*rows,stride] @ VT[512,stride]^T.
// Eight query rows share the causal prefix. op[6] selects a final BF16 cast.
FUNC void pv(Op op, U rows, U prefix) {
    constexpr U M = 128, N = 128, D = 512, BK = 64, C0 = 8;
    constexpr U SLOT = M * BK, STAGES = 4;
    const U stripe = op[26] ? op[26] : 512;
    const U begin=op[27], end=rows>2048 && begin+stripe<rows ? begin+stripe : rows;
    const U stride = op[4] ? op[4] : rows, tasks = (end-begin) / 8 * (D / N);
    auto x = gm((FP)op[1]), vt = gm((FP)op[2]);
    LocalTensor<float> a(TPosition::A1, 0, STAGES * SLOT);
    LocalTensor<float> b(TPosition::B1, STAGES * SLOT * sizeof(float), STAGES * SLOT);
    LocalTensor<float> a0(TPosition::A2, 0, 2 * SLOT);
    LocalTensor<float> b0(TPosition::B2, 0, 2 * SLOT);
    LocalTensor<float> c0(TPosition::CO1, 0, M * N);

    SetHF32Mode(false);
    for (U s = 0; s < STAGES; ++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    for (U task = GetBlockIdx(); task < tasks; task += AIC) {
        const U group = task / (D / N), col = task % (D / N) * N;
        const U row = group * M;
        const U k = op[5] ? begin + (group / 2 + 1) * 16 : stride;
        const U steps = (k + BK - 1) / BK;
        for (U it = 0; it < steps + STAGES - 1; ++it) {
            if (it < steps) {
                const U s = it % STAGES, first = it * BK;
                Nd2NzParams nd{};
                nd.ndNum = 1;
                nd.nValue = M;
                nd.dValue = k-first < BK ? k-first : BK;
                nd.srcDValue = stride;
                nd.dstNzC0Stride = M;
                nd.dstNzNStride = nd.dstNzMatrixStride = 1;
                WaitFlag<HardEvent::MTE1_MTE2>(s);
                DataCopy(a[s*SLOT], x[row*stride+first], nd);
                DataCopy(b[s*SLOT], vt[col*stride+first], nd);
                SetFlag<HardEvent::MTE2_MTE1>(s);
            }
            if (it < STAGES - 1) continue;
            const U step = it - (STAGES-1), s = step % STAGES, h = step % 2;
            const U depth = k-step*BK < BK ? k-step*BK : BK;
            LoadData2DParams ap{}, bp{};
            ap.repeatTimes = depth / C0;
            ap.srcStride = M / 16;
            bp.repeatTimes = N * depth / (16 * C0);
            bp.srcStride = 1;
            WaitFlag<HardEvent::M_MTE1>(h);
            WaitFlag<HardEvent::MTE2_MTE1>(s);
            for (U r = 0; r < M; r += 16)
                LoadData(a0[h*SLOT+r*depth], a[s*SLOT+r*C0], ap);
            LoadData(b0[h*SLOT], b[s*SLOT], bp);
            SetFlag<HardEvent::MTE1_MTE2>(s);
            SetFlag<HardEvent::MTE1_M>(h);

            MmadParams mm{};
            mm.m = M;
            mm.n = N;
            mm.k = depth;
            mm.cmatrixInitVal = step == 0;
            WaitFlag<HardEvent::MTE1_M>(h);
            if (step == 0) WaitFlag<HardEvent::FIX_M>(0);
            Mmad(c0, a0[h*SLOT], b0[h*SLOT], mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(h);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 fix(N, M, M, D, false);
        if (op[6]) {
            auto y = gm((Ptr)op[3]+(prefix+begin)*16*D);
            fix.quantPre = QuantMode_t::F322BF16;
            Fixpipe<BF, float, CFG_ROW_MAJOR>(y[row*D+col], c0, fix);
        } else {
            auto y = gm((FP)op[3]+(prefix+begin)*16*D);
            Fixpipe<float, float, CFG_ROW_MAJOR>(y[row*D+col], c0, fix);
        }
        SetFlag<HardEvent::FIX_M>(0);
    }
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    for (U s = 0; s < STAGES; ++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
}
}
