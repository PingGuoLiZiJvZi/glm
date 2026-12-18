#pragma once
#include "common.h"

namespace glm {
// op34: Q[rows,16,512] and paged BF16 KV -> raw FP32 [rows,16,2064].
// Zero-fill the unused part of each request's last panel and any later panels.
FUNC void decoded_qk(Op op, U rows, IP req, U first=0, FP panel=nullptr) {
    constexpr U M = 16, D = 512, N = 128, BK = 128, C0 = 16;
    constexpr U K = 2064, PANELS = 17, SLOT = N * BK;
    const U id = GetBlockIdx();
    if (id >= rows * PANELS) return;
    IP selected = (IP)op[3], table = (IP)op[4];
    // The scalar metadata can change on every iteration of the resident loop.
    dcci(table, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
    const U stride = op[5];
    auto query = gm((Ptr)op[1]), keys = gm((Ptr)op[2]);
    auto raw = gm(panel ? panel : (FP)op[6]);
    LocalTensor<BF> a(TPosition::A1, 0, M*D);
    LocalTensor<BF> b(TPosition::B1, M*D*sizeof(BF), N*D);
    LocalTensor<BF> a0(TPosition::A2, 0, M*D);
    LocalTensor<BF> b0(TPosition::B2, 0, 2*SLOT);
    LocalTensor<float> c0(TPosition::CO1, 0, M*N);

    for (U task = id; task < rows * PANELS; task += AIC) {
        const U row = task / PANELS, col = task % PANELS * N;
        const bool shared = panel && op[0]!=48;
        IP request = shared ? req : req + (first+row)*8;
        IP positions = selected + (first+row)*2056 + col;
        const U end = request[2] + 1 + (shared ? first + row - request[0] : 0);
        const I slot = request[3];
        const bool tail = col == 2048;
        const U width = tail ? 16 : N;
        const U count = end < 2048 ? end : 2048 + end%4;
        const U live = col >= count ? 0 : (count-col < width ? count-col : width);
        Nd2NzParams nd{};
        nd.ndNum = 1;
        nd.nValue = nd.dstNzC0Stride = M;
        nd.dValue = nd.srcDValue = D;
        nd.dstNzNStride = nd.dstNzMatrixStride = 1;
        DataCopy(a, query[(first+row)*M*D], nd);
        if (live < width) {
            InitConstValue(b.ReinterpretCast<uint16_t>(),
                           InitConstValueParams<uint16_t>{1, uint16_t(width*D/C0), 0, 0});
            PipeBarrier<PIPE_MTE2>();
        }
        nd.dstNzC0Stride = width;
        bool valid = slot >= 0;
        for (U i = 0; valid && i < live; i += 4) {
            // ix_emit and the parallel AIV check the consecutive pool lanes.
            // One aligned run cannot cross a logical page.
            const U pos = positions[i], logical = pos / 128;
            const U run = live-i < 4 ? live-i : 4;
            if (pos%4 || pos >= end || run > end-pos || logical >= stride) {
                valid = false;
                break;
            }
            const I page = table[L(slot)*stride + logical];
            if (page < 0) {
                valid = false;
                break;
            }
            nd.nValue = run;
            DataCopy(b[i*C0], keys[(L(page)*128 + pos%128)*D], nd);
        }
        if (!valid) {
            PipeBarrier<PIPE_MTE2>();
            InitConstValue(b.ReinterpretCast<uint16_t>(),
                           InitConstValueParams<uint16_t>{1, uint16_t(width*D/C0), 0, 0x7fc0});
        }

        LoadData2DParams ap{}, bp{};
        ap.repeatTimes = D / C0;
        bp.repeatTimes = width * BK / (16*C0);
        ap.srcStride = bp.srcStride = 1;
        SetFlag<HardEvent::MTE2_MTE1>(0);
        WaitFlag<HardEvent::MTE2_MTE1>(0);
        LoadData(a0, a, ap);
        for (U step = 0; step < D/BK; ++step) {
            const U h = step%2;
            if (step >= 2) WaitFlag<HardEvent::M_MTE1>(h);
            LoadData(b0[h*SLOT], b[step*width*BK], bp);
            SetFlag<HardEvent::MTE1_M>(h);
            MmadParams mm{};
            mm.m = M;
            mm.n = width;
            mm.k = BK;
            mm.cmatrixInitVal = step == 0;
            WaitFlag<HardEvent::MTE1_M>(h);
            Mmad(c0, a0[step*M*BK], b0[h*SLOT], mm);
            PipeBarrier<PIPE_M>();
            if (step+2 < D/BK) SetFlag<HardEvent::M_MTE1>(h);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 fix(width, M, M, K, false);
        Fixpipe<float, float, CFG_ROW_MAJOR>(raw[row*M*K+col], c0, fix);
        if (task+AIC < rows*PANELS) PipeBarrier<PIPE_ALL>();
    }
}

// One panel owns the whole K reduction for its request and columns.
DEV void decoded_pv_panel(Op op, U task, U width, U bk, U start, U bank) {
    constexpr U M = 16, D = 512, K = 2064, C0 = 8, STAGES = 4;
    constexpr U AS = M*256, BS = 32*256;
    const U steps = (K+bk-1)/bk;
    const U row = task*width / D, col = task*width % D;
    auto prob = gm((FP)op[1] + row*M*K);
    auto vt = gm((FP)op[2] + (row+bank)*K*D + col*C0);
    auto out = gm((Ptr)op[3] + (start+row)*M*D + col);
    LocalTensor<float> a(TPosition::A1, 0, STAGES*AS);
    LocalTensor<float> b(TPosition::B1, STAGES*AS*sizeof(float), STAGES*BS);
    LocalTensor<float> a0(TPosition::A2, 0, 2*AS);
    LocalTensor<float> b0(TPosition::B2, 0, 2*BS);
    LocalTensor<float> c0(TPosition::CO1, 0, M*128);

    for (U it = 0; it < steps + STAGES-1; ++it) {
        if (it < steps) {
            const U s = it%STAGES, first = it*bk;
            const U depth = K-first < bk ? K-first : bk;
            Nd2NzParams nd{};
            nd.ndNum = 1;
            nd.nValue = nd.dstNzC0Stride = M;
            nd.dValue = depth;
            nd.srcDValue = K;
            nd.dstNzNStride = nd.dstNzMatrixStride = 1;
            if (it >= STAGES) WaitFlag<HardEvent::MTE1_MTE2>(s);
            DataCopy(a[s*AS], prob[first], nd);
            // Each NZ row contains 512 contiguous blocks of eight floats.
            DataCopy(b[s*BS], vt[first*D],
                     DataCopyParams{uint16_t(depth/C0), uint16_t(width), uint16_t(D-width), 0});
            SetFlag<HardEvent::MTE2_MTE1>(s);
        }
        if (it < STAGES-1) continue;
        const U step = it-(STAGES-1), s = step%STAGES, h = step%2;
        const U depth = K-step*bk < bk ? K-step*bk : bk;
        LoadData2DParams ap{}, bp{};
        ap.repeatTimes = depth / C0;
        bp.repeatTimes = width * depth / (16*C0);
        ap.srcStride = bp.srcStride = 1;
        if (step >= 2) WaitFlag<HardEvent::M_MTE1>(h);
        WaitFlag<HardEvent::MTE2_MTE1>(s);
        LoadData(a0[h*AS], a[s*AS], ap);
        LoadData(b0[h*BS], b[s*BS], bp);
        if (step+STAGES < steps) SetFlag<HardEvent::MTE1_MTE2>(s);
        SetFlag<HardEvent::MTE1_M>(h);
        MmadParams mm{};
        mm.m = M;
        mm.n = width;
        mm.k = depth;
        mm.cmatrixInitVal = step == 0;
        WaitFlag<HardEvent::MTE1_M>(h);
        Mmad(c0, a0[h*AS], b0[h*BS], mm);
        PipeBarrier<PIPE_M>();
        if (step+2 < steps) SetFlag<HardEvent::M_MTE1>(h);
    }
    SetFlag<HardEvent::M_FIX>(0);
    WaitFlag<HardEvent::M_FIX>(0);
    FixpipeParamsV220 fix(width, M, M, D, false);
    fix.quantPre = QuantMode_t::F322BF16;
    Fixpipe<BF, float, CFG_ROW_MAJOR>(out, c0, fix);
}

// op35: FP32 P[rows,16,2064] @ V_NZ[rows,258,512,8] -> BF16 [rows,16,512].
FUNC void decoded_pv(Op op, U rows, U start=0, U bank=0) {
    const U id = GetBlockIdx();
    U width = 32*rows;
    if (rows > 2) {
        // Compare bytes moved by the busiest core, including repeated P.
        constexpr U P = 16*2064*4, VY = 2064*4 + 16*2;
        const U narrow = (8*rows+AIC-1)/AIC * (P + 64*VY);
        const U wide = (4*rows+AIC-1)/AIC * (P + 128*VY);
        width = wide <= narrow ? 128 : 64;
    }
    const U tasks = rows*512/width, bk = 8192/width;
    if (id >= tasks) return;
    SetHF32Mode(false);
    for (U task = id; task < tasks; task += AIC) {
        decoded_pv_panel(op, task, width, bk, start, bank);
        if (task+AIC < tasks) PipeBarrier<PIPE_ALL>();
    }
}
}
