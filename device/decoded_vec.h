#pragma once
#include "vector.h"

namespace glm {
// A partial tile ends with up to three positions outside complete pools.
// The allocator checks slot and physical-page capacity before dispatch.
DEV bool decoded_load(Op op, I slot, U end, LocalTensor<I> selected, U live, B raw, bool cached_pages) {
    if (slot<0) return false;
    const U stride=op[4];
    IP pages=(IP)op[3]+L(slot)*stride;
    U cached=stride;
    I page=-1;
    for (U i=0; i<live; i+=4) {
        U pos=selected.GetValue(i), run=live-i<4 ? live-i : 4;
        U logical=pos/128;
        if (pos>=end || pos%4 || pos+run>end || logical>=stride ||
            (run<4 && pos+run!=end)) return false;
        for (U j=1; j<run; ++j)
            if (U(selected.GetValue(i+j))!=pos+j) return false;
        if (logical!=cached) {
            if (!cached_pages) flush(pages+logical);
            page=pages[logical];
            if (page<0) return false;
            cached=logical;
        }
        L offset=(L(page)*128+pos%128)*512;
        DataCopy(raw[i*512], gm((Ptr)op[1]+offset), run*512);
    }
    return true;
}

DEV void vt_selection(Op op,U row,U tile,U tail,LocalTensor<I> selected) {
    IP positions=(IP)op[2]+row*2056;
    const U full=(127-tile)/AIV+1;
    DataCopy(selected,gm(positions+tile*16),
             DataCopyParams{uint16_t(full),2,uint16_t((AIV-1)*2),0});
    if (tile+full*AIV==128 && tail)
        DataCopyPad(selected[full*16],gm(positions+2048),
                    DataCopyExtParams{1,tail*4,0,0,0},
                    DataCopyPadExtParams<I>{false,0,0,0});
}

// op 36. Independent decode requests with a per-row visible length.
// [1] BF16 KV, [2] I32 selected[rows,2056], [3,4] page table and stride,
// [5] FP32 VT[rows,258,512,8]. Carry round-robin assignment across rows.
template<bool Stream=false> FUNC void decoded_vt(Op op, U rows, U id, IP req, U first=0, FP panel=nullptr, bool individual=false) {
    auto offsets=f().ReinterpretCast<U>();
    auto padded=f(Stream ? 20480 : 12288);
    auto selection=f(Stream ? 37120 : 20608).ReinterpretCast<I>();
    if constexpr (Stream) for (U bank=0;bank<2;++bank) {
        SetFlag<HardEvent::V_MTE2>(bank);
        SetFlag<HardEvent::MTE3_V>(bank);
    }
    U tile=id;
    // A streamed panel contains at most six rows. Issue all selections
    // together and use separate raw and result buffers for adjacent tiles.
    if constexpr (Stream) {
        for (U r=0; r<rows; ++r) {
            IP record=individual ? req+(first+r)*8 : req;
            U end=record[2]+1+(individual ? 0 : first+r-record[0]);
            vt_selection(op,first+r,tile,end%4,selection[r*64]);
            tile=(tile+AIV-129%AIV)%AIV;
        }
    } else vt_selection(op,0,tile,(req[2]+1)%4,selection);
    tile=id;
    U bank=0;
    {
        // j = 8*column + row. The offsets of Gather are in bytes.
        auto index=offsets.ReinterpretCast<I>();
        auto column=f(4096).ReinterpretCast<I>();
        CreateVecIndex(index,I(0),4096); v();
        ShiftRight(column.ReinterpretCast<U>(),offsets,3U,4096); v();
        Muls(index,index,I(520*4),4096);
        Muls(column,column,I((8*520-1)*4),4096); v();
        Sub(index,index,column,4096); v();
    }
    fence<HardEvent::MTE2_S>();
    for (U r=0;r<rows;++r) {
        const bool shared=Stream && !individual;
        IP record=shared ? req : req+(first+r)*8;
        const U end=record[2]+1+(shared ? first+r-record[0] : 0), tail=end%4;
        const I slot=record[3];
        auto selected=selection[Stream ? r*64 : 0];
        if constexpr (!Stream) {
            if (r) {
                vt_selection(op,r,tile,tail,selected);
                fence<HardEvent::MTE2_S>();
            }
        }
        for (U j=0; tile<129; tile+=AIV,++j) {
            if constexpr (Stream) WaitFlag<HardEvent::V_MTE2>(bank);
            auto raw=bf(Stream ? 28800+bank*4096 : 20672);
            auto out=f(4096+bank*8192);
            const U count=end<2048 ? end : 2048+tail;
            const U col=tile*16;
            U live=col>=count ? 0 : (count-col<16 ? count-col : 16);
            if (!live) {
                if constexpr (Stream) {
                    SetFlag<HardEvent::V_MTE2>(bank);
                    WaitFlag<HardEvent::MTE3_V>(bank);
                }
                Duplicate(out,0.f,8192);
            } else {
                bool valid=decoded_load(op,slot,end,selected[j*16],live,raw,Stream);
                if (live<16) Duplicate(padded[live*520],0.f,(16-live)*520);
                // Drain even a partially issued read on the invalid path.
                fence<HardEvent::MTE2_V>();
                if (valid) {
                    for (U d=0; d<512; d+=64)
                        Cast(padded[d],raw[d],RoundMode::CAST_NONE,64,uint8_t(live),
                             {1,1,65,32});
                } else {
                    Duplicate(padded.ReinterpretCast<I>(),I(0x7fc00000),live*520);
                }
                v();
                if constexpr (Stream) {
                    SetFlag<HardEvent::V_MTE2>(bank);
                    WaitFlag<HardEvent::MTE3_V>(bank);
                }
                Gather(out,padded,offsets,0U,4096);
                Gather(out[4096],padded[8*520],offsets,0U,4096);
            }
            fence<HardEvent::V_MTE3>();
            auto dest=gm((Stream ? panel : (FP)op[5])+(r*129+tile)*8192);
            DataCopy(dest,out,8192);
            if constexpr (Stream) {
                SetFlag<HardEvent::MTE3_V>(bank);
                bank^=1;
            } else wait();
        }
        tile-=129;
    }
    if constexpr (Stream) for (U i=0;i<2;++i) {
        WaitFlag<HardEvent::MTE3_V>(i);
        WaitFlag<HardEvent::V_MTE2>(i);
    }
    if constexpr (Stream) wait();
}

// A full 64-lane zero block completes the first reduction for tail==0.
DEV void decoded_head(Op op, U job, IP req, U step) {
    const U end=step ? U(req[2])+step+job/16 : U(req[(job/16)*8+2])+1;
    const U tail=end<2048 ? 0 : end%4, live=end<2048 ? end : 2048+tail;
    auto data=gm((FP)op[1]+job*2064);
    auto prob=f(), score=f(2112), partial=f(4224), result=f(4288), broad=f(4296);
    DataCopyPad(prob,data,DataCopyExtParams{1,live*4,0,0,0},
                DataCopyPadExtParams<float>{false,0,0,0.f});
    if (live<2048) Duplicate(score,-0x1p+125f,2112);
    else Duplicate(score[2048],-0x1p+125f,64);
    Duplicate(result,0.f,8); v();
    fence<HardEvent::MTE2_V>();
    Muls(score,prob,1.f/16.f,live); v();
    WholeReduceMax(partial,score,64,33,1,1,8,ReduceOrder::ORDER_ONLY_VALUE); v();
    WholeReduceMax(result,partial,33,1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE); v();
    Brcb(broad,result,1,{1,8});
    if (live<2048) Duplicate(prob,0.f,2112);
    else Duplicate(prob[2048],0.f,64);
    Duplicate(partial,0.f,64); v();
    Sub(score,score,broad,64,33,{1,1,0,8,8,0}); v();
    Exp(prob,score,live); v();
    WholeReduceSum(partial,prob,64,33,1,1,8);
    Duplicate(score[2048],0.f,64); v();
    WholeReduceSum(result,partial,64,1,1,1,8); v();
    Brcb(broad,result,1,{1,8}); v();
    Div(score,prob,broad,64,32,{1,1,0,8,8,0});
    if (tail) Div(score[2048],prob[2048],broad,tail,1,{1,1,0,8,8,0});
    fence<HardEvent::V_MTE3>();
    DataCopy(data,score,2064);
    wait();
}

// op 37. In-place FP32 raw -> probabilities [rows,16,2064].
FUNC void decoded_softmax(Op op, U rows, U id, IP req, U step=0) {
    for (U job=id; job<rows*16; job+=AIV)
        decoded_head(op,job,req,step);
}
}
