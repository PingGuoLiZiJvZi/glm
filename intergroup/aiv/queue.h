#pragma once
#include "kernel_operator.h"

namespace pp2 {
using namespace AscendC;
using U=uint32_t;
using L=uint64_t;
constexpr U TILE=32768, DATA=65536, RING=4, MAX_CORES=40;
#define LOCAL __aicore__ inline
#define DRAIN PipeBarrier<PIPE_ALL>()

template<class T> LOCAL GlobalTensor<T> addr(GM_ADDR p) {
    GlobalTensor<T> g;
    g.SetGlobalBuffer((__gm__ T*)p);
    return g;
}
LOCAL void publish(GM_ADDR p, U value, LocalTensor<U> tag) {
    Duplicate(tag,value,8); DRAIN;
    DataCopy(addr<U>(p),tag,8); DRAIN;
}
LOCAL bool wait_tag(GM_ADDR p, U value, LocalTensor<U> tag) {
    L start=GetSystemCycle();
    do {
        DataCopy(tag,addr<U>(p),8); DRAIN;
        if(tag.GetValue(0)==value && tag.GetValue(7)==value) return true;
    } while(GetSystemCycle()-start<12500000ULL);
    return false;
}
LOCAL void run(GM_ADDR src,GM_ADDR dst,GM_ADDR tx,GM_ADDR rx,GM_ADDR status,
               U bytes,U gen,U mode) {
    const U id=GetBlockIdx(), cores=GetBlockNum();
    LocalTensor<uint16_t> from(TPosition::VECCALC,0,TILE/2);
    LocalTensor<uint16_t> to(TPosition::VECCALC,TILE,TILE/2);
    LocalTensor<U> tag(TPosition::VECCALC,2*TILE,8);
    const U units=bytes/32, part=units/cores, extra=units%cores;
    const U length=(part+(id<extra))*32;
    const U base=(id*part+(id<extra?id:extra))*32;
    U rounds=(length+TILE-1)/TILE;
    U lag=(mode==3 && rounds>1)?1:0;
    for(U i=0;i<rounds+lag;++i) {
        if((mode&1) && i<rounds) {
            U sid=(i%RING)*MAX_CORES+id;
            U off=i*TILE, n=length-off<TILE ? length-off : TILE;
            if(i>=RING && !wait_tag(tx+sid*256+128,gen+i+1-RING,tag)) {
                publish(status+id*32,1,tag); return;
            }
            DataCopy(from,addr<uint16_t>(src+base+off),n/2); DRAIN;
            DataCopy(addr<uint16_t>(tx+DATA+sid*TILE),from,n/2); DRAIN;
            publish(tx+sid*256,gen+i+1,tag);
        }
        if((mode&2) && i>=lag) {
            U r=i-lag,sid=(r%RING)*MAX_CORES+id;
            U off=r*TILE, n=length-off<TILE ? length-off : TILE;
            if(!wait_tag(rx+sid*256,gen+r+1,tag)) {
                publish(status+id*32,2,tag); return;
            }
            DataCopy(to,addr<uint16_t>(rx+DATA+sid*TILE),n/2); DRAIN;
            DataCopy(addr<uint16_t>(dst+base+off),to,n/2); DRAIN;
            publish(rx+sid*256+128,gen+r+1,tag);
        }
    }
    publish(status+id*32,gen,tag);
}
}
