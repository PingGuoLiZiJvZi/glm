#pragma once
#include "common.h"

namespace glm {
// Only for decode op 1 and the immutable KDA matrices packed by cube.pack.
// All AICs execute this path together and consume exactly one flag 5.
DEV bool prefetch_kda(Op op, U rows) {
    return rows && rows <= 16 && !op[9] &&
           ((op[4] == 4096 && op[5] == 6416) || (op[4] == 2048 && op[5] == 4096));
}

template<bool QKV, bool Pair> struct KdaPanel {
    static constexpr U K = QKV ? 4096 : 2048;
    static constexpr U WIDER = QKV ? 41 : 16;
    static constexpr U WAVES = QKV ? 3 : 2;
    static constexpr U BK = 128;
    static constexpr U PER = QKV ? 3 : 4;
    static constexpr U GROUPS = (K / BK + PER - 1) / PER;
    static constexpr U TOTAL = WAVES * GROUPS;
    static constexpr U SLOT = PER * BK * 112;
    static_assert((16 * K + 4 * SLOT) * sizeof(BF) <= 512 * 1024, "L1 overflow");

    static DEV U panel_for(U id, U wave) {
        if constexpr (Pair) wave = wave ? wave-1 : 2;
        return id + wave * AIC;
    }

    static DEV U col(U panel) {
        return panel * 96 + (panel < WIDER ? panel : WIDER) * 16;
    }

    static DEV U steps(U group) {
        return group == GROUPS - 1 ? K / BK - (GROUPS - 1) * PER : PER;
    }

    static DEV void fetch(LocalTensor<BF> b, Ptr w, U id, U i) {
        const U group = i % GROUPS, panel = panel_for(id, i / GROUPS);
        const U width = panel < WIDER ? 112 : 96;
        const U s = i % 4;
        // Each group is contiguous within one packed [K/16, width, 16]
        // panel. In particular QKV group 10 has only two K128 steps.
        const U offset = col(panel) * K + group * PER * BK * width;
        DataCopy(b[s * SLOT], gm(w + offset), steps(group) * BK * width);
        SetFlag<HardEvent::MTE2_MTE1>(s);
    }
};

template<bool QKV, bool Pair=false> FUNC void kda_fixed_projection(Op op, U rows) {
    using P = KdaPanel<QKV,Pair>;
    constexpr U AE = 16 * P::BK, BE = 128 * P::BK;
    const U id = GetBlockIdx();
    Ptr w = (Ptr)op[2];
    LocalTensor<BF> a(TPosition::A1, 0, 16 * P::K);
    LocalTensor<BF> b(TPosition::B1, 16 * P::K * sizeof(BF), 4 * P::SLOT);
    LocalTensor<BF> a0(TPosition::A2, 0, 2 * AE);
    LocalTensor<BF> b0(TPosition::B2, 0, 2 * BE);
    LocalTensor<float> c0(TPosition::CO1, 0, 16 * 128);

    constexpr U IN = 16 * P::K + 4 * P::SLOT;
    constexpr U TAIL = (P::TOTAL % 4) * P::SLOT;
    static_assert(!Pair || (IN + 2 * AE)*sizeof(BF) <= 512*1024, "KDA L1 limit");
    static_assert(!Pair || 2 * BE <= P::SLOT, "KDA weight slot");
    LocalTensor<BF> low(TPosition::A1, IN*sizeof(BF), 2*AE);
    const U cols = id < 8 ? 112 : 96;
    const U col = id*96 + (id<8 ? id : 8)*16;

    for (U s = 0; s < 4; ++s) P::fetch(b, w, id, s);
    if constexpr (Pair) {
        // While the PP1 short mHC input is pending, use the idle A slot to
        // bring the next six groups into L2. The same MTE2 pipe issues the
        // activation transfer only after the publication flag.
        if (op[16]) {
            U panel=P::panel_for(id,0);
            U width=panel<P::WIDER ? 112 : 96;
            for (U g=4;g<10;++g)
                DataCopy(a,gm(w+P::col(panel)*P::K+g*P::PER*P::BK*width),P::PER*P::BK*width);
            // The following ND-to-NZ activation load reuses this L1 range.
            PipeBarrier<PIPE_MTE2>();
        }
    }
    CrossCoreWaitFlag(5);
    Nd2NzParams nd{};
    nd.ndNum = 1;
    nd.nValue = rows;
    nd.dValue = P::K;
    nd.srcDValue = op[7];
    nd.dstNzC0Stride = 16;
    nd.dstNzNStride = nd.dstNzMatrixStride = 1;
    DataCopy(a, gm((Ptr)op[1]), nd);
    SetFlag<HardEvent::MTE2_MTE1>(4);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::MTE2_MTE1>(4);
    for (U wave = 0; wave < P::WAVES; ++wave) {
        const U panel = P::panel_for(id, wave);
        const U width = panel < P::WIDER ? 112 : 96;
        LoadData2DParams ap{}, bp{};
        ap.repeatTimes = P::BK / 16;
        bp.repeatTimes = width * P::BK / 256;
        ap.srcStride = bp.srcStride = 1;
        MmadParams mm{};
        mm.m = 16;
        mm.n = width;
        mm.k = P::BK;
        for (U group = 0; group < P::GROUPS; ++group) {
            const U i = wave * P::GROUPS + group, s = i % 4;
            WaitFlag<HardEvent::MTE2_MTE1>(s);
            for (U t = 0; t < P::steps(group); ++t) {
                const U k = group * P::PER + t, h = k % 2;
                WaitFlag<HardEvent::M_MTE1>(h);
                LoadData(a0[h * AE], a[k * AE], ap);
                LoadData(b0[h * BE], b[s * P::SLOT + t * P::BK * width], bp);
                SetFlag<HardEvent::MTE1_M>(h);
                mm.cmatrixInitVal = k == 0;
                WaitFlag<HardEvent::MTE1_M>(h);
                if (!k) WaitFlag<HardEvent::FIX_M>(0);
                Mmad(c0, a0[h * AE], b0[h * BE], mm);
                PipeBarrier<PIPE_M>();
                SetFlag<HardEvent::M_MTE1>(h);
            }
            // Only the last L1->L0 read releases this slot. The next group
            // can belong to a different panel with a different width.
            if (i + 4 < P::TOTAL) {
                SetFlag<HardEvent::MTE1_MTE2>(s);
                WaitFlag<HardEvent::MTE1_MTE2>(s);
                P::fetch(b, w, id, i + 4);
            } else if constexpr (Pair) {
                if (i+4 == P::TOTAL) {
                    // Both 128-deep panels fit the first retired L1 slot.
                    SetFlag<HardEvent::MTE1_MTE2>(s);
                    WaitFlag<HardEvent::MTE1_MTE2>(s);
                    Ptr weights = (Ptr)op[13] + col*128;
                    DataCopy(b[TAIL], gm(weights), cols*128);
                    DataCopy(b[TAIL+BE], gm(weights+2048*128), cols*128);
                    SetFlag<HardEvent::MTE2_MTE1>(5);
                }
            }
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 fix(width, rows, 16, U(op[6]), false);
        fix.quantPre = QuantMode_t::F322BF16;
        auto y = gm((Ptr)op[3] + P::col(panel));
        Fixpipe<BF, float, CFG_ROW_MAJOR>(y, c0, fix);
        SetFlag<HardEvent::FIX_M>(0);
        if constexpr (Pair) {
            // Panel 40..59 includes both 128-wide inputs. Join all FIX
            // writers only after doing another complete QKV wave.
            if (!wave) CrossCoreSetFlag<0, PIPE_FIX>(6);
            if (wave == 1) {
                CrossCoreWaitFlag(6);
                nd.dValue = 256;
                nd.srcDValue = 6416;
                DataCopy(low, gm((Ptr)op[3] + 6160), nd);
                SetFlag<HardEvent::MTE2_MTE1>(4);
            }
        }
    }
    if constexpr (Pair) {
        LoadData2DParams ap{}, bp{};
        ap.repeatTimes = 8;
        bp.repeatTimes = cols/2;
        ap.srcStride = bp.srcStride = 1;
        WaitFlag<HardEvent::MTE2_MTE1>(4);
        WaitFlag<HardEvent::MTE2_MTE1>(5);
        for (U h=0; h<2; ++h) {
            WaitFlag<HardEvent::M_MTE1>(h);
            LoadData(a0[h*AE], low[h*AE], ap);
            LoadData(b0[h*BE], b[TAIL+h*BE], bp);
            SetFlag<HardEvent::MTE1_M>(h);
            MmadParams mm{};
            mm.m = 16;
            mm.n = cols;
            mm.k = 128;
            mm.cmatrixInitVal = true;
            WaitFlag<HardEvent::MTE1_M>(h);
            WaitFlag<HardEvent::FIX_M>(0);
            Mmad(c0, a0[h*AE], b0[h*BE], mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(h);
            SetFlag<HardEvent::M_FIX>(0);
            WaitFlag<HardEvent::M_FIX>(0);
            FixpipeParamsV220 fix(cols, rows, 16, 2048, false);
            fix.quantPre = QuantMode_t::F322BF16;
            auto y = gm((Ptr)op[14+h] + col);
            Fixpipe<BF, float, CFG_ROW_MAJOR>(y, c0, fix);
            SetFlag<HardEvent::FIX_M>(0);
        }
    }
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
}

DEV void project_prefetch(Op op, U rows) {
    if (op[4] == 4096 && op[13]) kda_fixed_projection<true,true>(op, rows);
    else if (op[4] == 4096) kda_fixed_projection<true>(op, rows);
    else kda_fixed_projection<false>(op, rows);
}
}
