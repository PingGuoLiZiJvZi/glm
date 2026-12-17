#pragma once
#include "common.h"
#include "paired.h"
#include "qkv_pairs.h"

namespace glm {
// X[M,K] @ W[N,K]^T. K is a multiple of 128, N a multiple of 16.
// Both leading strides count elements. X and Y may start inside larger rows.
// The W layout is built once by glm_mega.cube.pack. See cube.md for limits.
template<class T, class Acc, bool Grouped = false, U Heads = 1, bool StreamTP = false,
         bool StreamUp = false>
FUNC void project_typed(Op op, U rows) {
    constexpr U MT = 128, SLOTS = 4, C0 = 32 / sizeof(T);
    constexpr U BK = 8 * C0, SLOT = MT * BK;
    const U k = op[4], n = op[5], ldy = op[6], ldx = op[7];
    const U waves = (n + AIC * MT - 1) / (AIC * MT);
    const U panels = Heads == 16 ? (n+127) / 128 : (n / 16 < waves * AIC ? n / 16 : waves * AIC);
    const U units = n / 16 / panels, wider = n / 16 % panels;
    U tiles = op[31] && op[31]<=MT ? 1 : (rows + MT - 1) / MT;
    IP table = (IP)op[8];
    if constexpr (Grouped) {
        // The AIV producer can reuse this table across rounds and layers.
        // CrossCoreWaitFlag handles publication, dcci the AIC scalar cache.
        dcci(table, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
        tiles = table[0];
    }
    const U tasks = tiles * Heads * panels;
    const U id = GetBlockIdx();
    if constexpr (StreamUp) {
        // Every AIC/AIV pair exchanges exactly one flag, even on an empty rank.
        if (!expert_prefix(tiles)) CrossCoreSetFlag<2, PIPE_FIX>(8);
    }
    if (id >= tasks) return;

    auto x = gm((__gm__ T*)op[1]);
    auto w = gm((__gm__ T*)op[2]);
    LocalTensor<T> a(TPosition::A1, 0, SLOTS * SLOT);
    LocalTensor<T> b(TPosition::B1, SLOTS * SLOT * sizeof(T), SLOTS * SLOT);
    LocalTensor<T> a0(TPosition::A2, 0, 2 * SLOT);
    LocalTensor<T> b0(TPosition::B2, 0, 2 * SLOT);
    LocalTensor<Acc> c0(TPosition::CO1, 0, MT * MT);

    for (U s = 0; s < SLOTS; ++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    SetFlag<HardEvent::M_MTE1>(0);
    SetFlag<HardEvent::M_MTE1>(1);
    SetFlag<HardEvent::FIX_M>(0);
    for (U task = id; task < tasks; task += AIC) {
        const U panel = task % panels;
        const U col = (panel * units + (panel < wider ? panel : wider)) * 16;
        const U width = (units + (panel < wider)) * 16;
        const U head = task / panels % Heads;
        const U tile = task / panels / Heads;
        U row, m, base = 0;
        if constexpr (Grouped) {
            // Each entry owns only live rows from a single local expert.
            // W is the concatenation of 72 independently packed matrices.
            const U desc = table[1 + tile];
            row = desc & 0xffff;
            m = ((desc >> 16) & 127) + 1;
            base = (desc >> 23) * n * k;
        } else {
            // Absorbed KV-B is packed by head, with 128 columns per panel.
            base = head * n * k;
            row = tile * MT;
            m = rows - row < MT ? rows - row : MT;
        }
        const U padded = (m + 15) / 16 * 16;
        const U steps = (k + BK - 1) / BK;
        for (U it = 0; it < steps + SLOTS - 1; ++it) {
            if (it < steps) {
                const U s = it % SLOTS;
                const U start = it * BK;
                const U depth = k - start < BK ? k - start : BK;
                Nd2NzParams nd{};
                nd.ndNum = 1;
                nd.nValue = m;
                nd.dValue = depth;
                nd.srcDValue = ldx;
                nd.dstNzC0Stride = padded;
                nd.dstNzNStride = nd.dstNzMatrixStride = 1;
                WaitFlag<HardEvent::MTE1_MTE2>(s);
                DataCopy(a[s * SLOT], x[row * ldx + head * k + start], nd);
                DataCopy(b[s * SLOT], w[base + col * k + start * width], depth * width);
                SetFlag<HardEvent::MTE2_MTE1>(s);
            }
            if (it < SLOTS - 1) continue;
            const U step = it - (SLOTS - 1), s = step % SLOTS, h = step % 2;
            const U depth = k - step * BK < BK ? k - step * BK : BK;
            // L1 NZ -> L0A ZZ. L0B is already in [K/C0,width,C0].
            LoadData2DParams ap{}, bp{};
            ap.repeatTimes = depth / C0;
            ap.srcStride = padded / 16;
            bp.repeatTimes = width * depth / (16 * C0);
            bp.srcStride = 1;
            WaitFlag<HardEvent::M_MTE1>(h);
            WaitFlag<HardEvent::MTE2_MTE1>(s);
            for (U r = 0; r < padded; r += 16) {
                LoadData(a0[h * SLOT + r * depth], a[s * SLOT + r * C0], ap);
            }
            LoadData(b0[h * SLOT], b[s * SLOT], bp);
            SetFlag<HardEvent::MTE1_MTE2>(s);
            SetFlag<HardEvent::MTE1_M>(h);

            MmadParams mm{};
            // A is ZZ even for the last isolated row. M=1 selects
            // contiguous vector A on V220. Only Fixpipe sees the live M.
            mm.m = padded;
            mm.n = width;
            mm.k = depth;
            mm.cmatrixInitVal = step == 0;
            WaitFlag<HardEvent::MTE1_M>(h);
            if (step == 0) WaitFlag<HardEvent::FIX_M>(0);
            Mmad(c0, a0[h * SLOT], b0[h * SLOT], mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(h);
        }

        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        U stride=ldy, outCol=head*n+col;
        L dst=op[3];
        if constexpr (Heads==2) {
            // Adjacent KDA inputs, independently packed 2048-wide outputs.
            if (head) dst=op[10];
            outCol=col;
        } else if constexpr (Heads==1 && sizeof(T)==2) {
            // For long KDA batches, stage the joined output in local memory.
            if (rows>=1024 && op[12] && op[30] && rows>=op[30]) dst=op[12];
            // 18 intact 16-column panels for IK, IG and IW.
            if (!StreamTP && op[9]==3) {
                if (col>=128) dst=op[9+col/128];
                stride=col>=256 ? 32 : 128;
                outCol=col%128;
            }
        }
        FixpipeParamsV220 fix(width, m, padded, stride, false);
        const U off = row * stride + outCol;
        if constexpr (sizeof(T) == 1) {
            auto y = gm((IP)op[3] + off);
            Fixpipe<I, I, CFG_ROW_MAJOR>(y, c0, fix);
        } else if (op[0] == 2) {
            auto y = gm((FP)op[3] + off);
            Fixpipe<float, float, CFG_ROW_MAJOR>(y, c0, fix);
        } else {
            auto y = gm((Ptr)dst + off);
            fix.quantPre = QuantMode_t::F322BF16;
            Fixpipe<BF, float, CFG_ROW_MAJOR>(y, c0, fix);
        }
        SetFlag<HardEvent::FIX_M>(0);
        if constexpr (StreamUp) {
            // Each local expert tile spans exactly two waves of 20 panels.
            if (task/AIC+1 == 2*expert_prefix(tiles))
                CrossCoreSetFlag<2, PIPE_FIX>(8);
        }
        if constexpr (StreamTP) {
            // Each AIC contributes twice per 128 rows. Signal its AIV
            // pair after the final store of its second panel, once only.
            if (task/AIC+1 == 2*tp_prefix(rows)/MT)
                CrossCoreSetFlag<2, PIPE_FIX>(8);
        }
    }
    WaitFlag<HardEvent::FIX_M>(0);
    WaitFlag<HardEvent::M_MTE1>(0);
    WaitFlag<HardEvent::M_MTE1>(1);
    for (U s = 0; s < SLOTS; ++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
}

FUNC void project(Op op, U rows) {
    if (op[0] == 3) {
        if (op[8] && op[15]) paired_experts(op);
        else if (op[8] && op[14]) project_typed<int8_t, I, true, 1, false, true>(op, rows);
        else if (op[8]) project_typed<int8_t, I, true>(op, rows);
        else project_typed<int8_t, I>(op, rows);
    } else if (rows>=256 && op[0]==1 && !op[9] && op[4]==2048 && op[5]==4096
               && op[6]==4096 && op[7]==2048) {
        qkv_pairs<true>(op,rows);
    } else if (rows>=256 && op[0]==1 && !op[9] && op[4]==4096 && op[5]==6416
               && op[6]==6416 && op[7]==4096) {
        qkv_pairs(op,rows);
    } else if (op[9] == 2) {
        project_typed<BF, float, false, 2>(op, rows);
    } else if (op[9] == 16) {
        const U live = op[26] ? rows-U(op[27]) : rows;
        project_typed<BF, float, false, 16>(op, op[26] && live>op[26] ? U(op[26]) : live);
    } else {
        project_typed<BF, float>(op, rows);
    }
}
}
