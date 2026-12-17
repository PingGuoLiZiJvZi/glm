#pragma once
#include "common.h"

namespace glm {
// Two output panels per core share a single A transfer and two independent
// INT32 accumulators. Each descriptor names a live tile of one expert.
FUNC void paired_experts(Op op) {
    constexpr U K=256, N=4096, MT=128, SLOTS=4, AS=MT*K, BS=208*K;
    IP table=(IP)op[8];
    dcci(table,cache_line_t::ENTIRE_DATA_CACHE,dcci_dst_t::CACHELINE_OUT);
    U tiles=table[0], prefix=expert_prefix(tiles);
    bool stream=op[14];
    if (stream && !prefix) CrossCoreSetFlag<2, PIPE_FIX>(8);
    if (!tiles) return;
    U id=GetBlockIdx(), k=op[4], steps=k/K;
    U col=(id*6+(id<16?id:16))*16, width=id<16?112:96;
    U col2=2176+id*96;
    auto x=gm((__gm__ int8_t*)op[1]), w=gm((__gm__ int8_t*)op[2]);
    auto y=gm((IP)op[3]);
    LocalTensor<int8_t> a(TPosition::A1,0,SLOTS*AS);
    LocalTensor<int8_t> b(TPosition::B1,SLOTS*AS,SLOTS*BS);
    LocalTensor<int8_t> a0(TPosition::A2,0,2*AS);
    LocalTensor<int8_t> b0(TPosition::B2,0,BS);
    LocalTensor<I> c0(TPosition::CO1,0,MT*208);
    for (U s=0;s<SLOTS;++s) SetFlag<HardEvent::MTE1_MTE2>(s);
    for (U s=0;s<4;++s) SetFlag<HardEvent::M_MTE1>(s);
    SetFlag<HardEvent::FIX_M>(0);
    for (U t=0;t<tiles;++t) {
        U desc=table[1+t], row=desc&0xffff, m=((desc>>16)&127)+1;
        U base=(desc>>23)*N*k, padded=(m+15)/16*16;
        Nd2NzParams nd{};
        nd.ndNum=1;
        nd.nValue=m;
        nd.dValue=K;
        nd.srcDValue=k;
        nd.dstNzC0Stride=padded;
        nd.dstNzNStride=nd.dstNzMatrixStride=1;
        LoadData2DParams ap{}, bp{};
        ap.repeatTimes=8;
        ap.srcStride=padded/16;
        bp.srcStride=1;
        MmadParams mm{};
        mm.m=padded;
        mm.k=K;
        for (U it=0;it<steps+SLOTS-1;++it) {
            if (it<steps) {
                U s=it%SLOTS;
                WaitFlag<HardEvent::MTE1_MTE2>(s);
                DataCopy(a[s*AS],x[row*k+it*K],nd);
                DataCopy(b[s*BS],w[base+col*k+it*K*width],K*width);
                DataCopy(b[s*BS+112*K],w[base+col2*k+it*K*96],K*96);
                SetFlag<HardEvent::MTE2_MTE1>(s);
            }
            if (it<SLOTS-1) continue;
            U step=it-(SLOTS-1), s=step%SLOTS, h=step%2;
            WaitFlag<HardEvent::M_MTE1>(2+h);
            WaitFlag<HardEvent::MTE2_MTE1>(s);
            for (U r=0;r<padded;r+=16)
                LoadData(a0[h*AS+r*K],a[s*AS+r*32],ap);
            // Issue panel 0 while MTE1 prepares panel 1. A can only be
            // recycled once the second matrix operation has consumed it.
            WaitFlag<HardEvent::M_MTE1>(0);
            bp.repeatTimes=width/2;
            LoadData(b0,b[s*BS],bp);
            SetFlag<HardEvent::MTE1_M>(0);
            mm.cmatrixInitVal=step==0;
            mm.n=width;
            WaitFlag<HardEvent::MTE1_M>(0);
            if (!step) WaitFlag<HardEvent::FIX_M>(0);
            Mmad(c0,a0[h*AS],b0,mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(0);
            WaitFlag<HardEvent::M_MTE1>(1);
            bp.repeatTimes=48;
            LoadData(b0[112*K],b[s*BS+112*K],bp);
            SetFlag<HardEvent::MTE1_MTE2>(s);
            SetFlag<HardEvent::MTE1_M>(1);
            mm.n=96;
            WaitFlag<HardEvent::MTE1_M>(1);
            Mmad(c0[112*MT],a0[h*AS],b0[112*K],mm);
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(1);
            SetFlag<HardEvent::M_MTE1>(2+h);
        }
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        FixpipeParamsV220 first(width,m,padded,N,false), second(96,m,padded,N,false);
        Fixpipe<I,I,CFG_ROW_MAJOR>(y[row*N+col],c0,first);
        Fixpipe<I,I,CFG_ROW_MAJOR>(y[row*N+col2],c0[112*MT],second);
        SetFlag<HardEvent::FIX_M>(0);
        if (stream && t+1==prefix) CrossCoreSetFlag<2,PIPE_FIX>(8);
    }
    WaitFlag<HardEvent::FIX_M>(0);
    for (U s=0;s<4;++s) WaitFlag<HardEvent::M_MTE1>(s);
    for (U s=0;s<SLOTS;++s) WaitFlag<HardEvent::MTE1_MTE2>(s);
}
}
