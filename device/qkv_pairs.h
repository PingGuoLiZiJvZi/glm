#pragma once
#include "common.h"

namespace glm {
// A pair of adjacent 16-column aligned packed panels shares the M128
// activation tiles along K. Each pair keeps two distinct accumulators.
template<bool Output=false> FUNC void qkv_pairs(Op op, U rows) {
    constexpr U M=128, K=Output ? 2048:4096, N=Output ? 4096:6416, BK=128, SLOTS=4;
    constexpr U PAIRS=Output ? 20:30, WIDE=Output ? 16:41;
    constexpr U AS=M*BK, BS=112*BK, CS=M*112;
    static_assert(SLOTS*(AS+2*BS)*2<=512*1024 && 2*CS*4<=128*1024, "QKV tiling");
    LocalTensor<BF> a(TPosition::A1,0,SLOTS*AS);
    LocalTensor<BF> b(TPosition::B1,SLOTS*AS*2,SLOTS*BS*2);
    LocalTensor<BF> a0(TPosition::A2,0,2*AS);
    LocalTensor<BF> b0(TPosition::B2,0,2*BS);
    LocalTensor<float> c0(TPosition::CO1,0,2*CS);
    Ptr dst=(Ptr)op[3];
    if constexpr (Output) {
        if (rows>=1024 && op[12] && rows>=op[30]) dst=(Ptr)op[12];
    }
    auto x=gm((Ptr)op[1]), w=gm((Ptr)op[2]), y=gm(dst);
    for (U s=0;s<SLOTS;++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    for (U s=0;s<4;++s) SetFlag<HardEvent::M_MTE1>(s);
    SetFlag<HardEvent::FIX_M>(0);
    const U count=(rows+M-1)/M*PAIRS;
    for (U t=GetBlockIdx();t<count;t+=AIC) {
        const U panel=t%PAIRS*2, row=t/PAIRS*M;
        const U m=rows-row<M ? rows-row : M, padded=(m+15)/16*16;
        const U col=panel*96+(panel<WIDE ? panel:WIDE)*16;
        const U left=panel<WIDE ? 112:96, right=panel+1<WIDE ? 112:96;
        Nd2NzParams nd{};
        nd.ndNum=1;
        nd.nValue=m;
        nd.dValue=BK;
        nd.srcDValue=K;
        nd.dstNzC0Stride=padded;
        nd.dstNzNStride=nd.dstNzMatrixStride=1;
        LoadData2DParams ap{}, bp{};
        ap.repeatTimes=BK/16;
        ap.srcStride=padded/16;
        bp.srcStride=1;
        MmadParams mm{};
        mm.m=padded;
        mm.k=BK;
        for (U it=0;it<K/BK+SLOTS-1;++it) {
            if (it<K/BK) {
                U s=it%SLOTS;
                WaitFlag<HardEvent::MTE1_MTE2>(s);
                DataCopy(a[s*AS],x[row*K+it*BK],nd);
                DataCopy(b[2*s*BS],w[col*K+it*BK*left],left*BK);
                DataCopy(b[(2*s+1)*BS],w[(col+left)*K+it*BK*right],right*BK);
                SetFlag<HardEvent::MTE2_MTE1>(s);
            }
            if (it<SLOTS-1) continue;
            U k=it-(SLOTS-1), s=k%SLOTS, h=k%2;
            WaitFlag<HardEvent::M_MTE1>(2+h);
            WaitFlag<HardEvent::MTE2_MTE1>(s);
            for (U r=0;r<padded;r+=16)
                LoadData(a0[h*AS+r*BK],a[s*AS+r*16],ap);
            mm.cmatrixInitVal=k==0;
            WaitFlag<HardEvent::M_MTE1>(0);
            bp.repeatTimes=left/2;
            LoadData(b0,b[2*s*BS],bp);
            SetFlag<HardEvent::MTE1_M>(0);
            mm.n=left;
            WaitFlag<HardEvent::MTE1_M>(0);
            if (!k) WaitFlag<HardEvent::FIX_M>(0);
            Mmad(c0,a0[h*AS],b0,mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_MTE1>(1);
            bp.repeatTimes=right/2;
            LoadData(b0[BS],b[(2*s+1)*BS],bp);
            SetFlag<HardEvent::MTE1_MTE2>(s);
            SetFlag<HardEvent::MTE1_M>(1);
            mm.n=right;
            WaitFlag<HardEvent::MTE1_M>(1);
            Mmad(c0[CS],a0[h*AS],b0[BS],mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_MTE1>(2+h);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 p(left,m,padded,N,false), q(right,m,padded,N,false);
        p.quantPre=q.quantPre=QuantMode_t::F322BF16;
        Fixpipe<BF,float,CFG_ROW_MAJOR>(y[row*N+col],c0,p);
        Fixpipe<BF,float,CFG_ROW_MAJOR>(y[row*N+col+left],c0[CS],q);
        SetFlag<HardEvent::FIX_M>(0);
        if constexpr (Output) {
            if (op[0]==40 && row+M==tp_prefix(rows))
                CrossCoreSetFlag<2,PIPE_FIX>(8);
        }
    }
    WaitFlag<HardEvent::FIX_M>(0);
    for (U s=0;s<4;++s) WaitFlag<HardEvent::M_MTE1>(s);
    for (U s=0;s<SLOTS;++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
}
}
