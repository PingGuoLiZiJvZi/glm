#pragma once
#include "bridge.h"
#include "back.h"
#include "replay.h"

namespace glm::wire {
// Additional descriptor words. A forward command and its later ACK
// share a header, but have distinct completion slots and queue tickets.
constexpr U ALT=10, PEERS=11, CLOCK=15, GROUP=16;
DEV void record(Op link,U field) {
    ((__gm__ L*)link[CLOCK])[field]=GetSystemCycle();
}
DEV bool agreement(Op link,U phase,bool good) {
    I ticket=link[TICKET];
    U lane=phase*32+((ticket-1)&1)*96;
    stamp((IP)link[GROUP+link[RANK]]+lane,good?ticket:-ticket);
    // Two phases are separate. No rank can reuse a lane without everyone
    // having advanced through the intervening phase.
    auto tag=f(10240).ReinterpretCast<I>();
    L start=GetSystemCycle();
    U pending=15^(1U<<link[RANK]);
    do {
        for (U p=0;p<4;++p) if (pending&(1U<<p))
            DataCopy(tag[p*8],gm((IP)link[GROUP+p]+lane),8);
        wait();
        for (U p=0;p<4;++p) if (pending&(1U<<p)) {
            I first=tag.GetValue(p*8);
            if (first!=tag.GetValue(p*8+7)) continue;
            if (first==-ticket) good=false;
            if (first==ticket || first==-ticket) pending^=(1U<<p);
        }
    } while (pending && GetSystemCycle()-start<link[LIMIT]);
    return good && !pending;
}
DEV void make_header(Op link,Op queue,Op item,IP req,IP status) {
    auto h=f().ReinterpretCast<I>();
    Duplicate(h,I(0),1024); wait();
    U count=status[1];
    h.SetValue(0,item[12]); h.SetValue(1,count);
    h.SetValue(2,status[2]); h.SetValue(3,status[5]);
    h.SetValue(4,(U(link[TICKET])-1)%2);
    for (U i=0;i<count;++i) {
        IP q=req+i*8, owner=(IP)queue[2]+q[7]*32;
        U off=8+12*i;
        for (U k=0;k<4;++k) h.SetValue(off+k,owner[8+k]);
        for (U k=0;k<3;++k) {
            h.SetValue(off+4+k,q[k]);
            h.SetValue(off+7+k,q[k+4]);
        }
    }
    wait(); DataCopy(gm((IP)link[HEADER]),h,1024); wait();
}
FUNC I distribute(Op link) {
    I ticket=link[TICKET];
    auto h=f().ReinterpretCast<I>();
    DataCopy(h,gm((IP)link[HEADER]),8); wait();
    U count=h.GetValue(1);
    if (h.GetValue(0)!=ticket-1 || !count || count>64) return -9;
    if (!link[RANK]) {
        I code=reverse(link,false,count);
        auto a=f().ReinterpretCast<I>();
        if (code>0) {
            DataCopy(a,gm((IP)link[FEEDBACK]),count*16); wait();
            for (U rank=1;rank<4;++rank) DataCopy(gm((IP)link[PEERS+rank]),a,count*16);
            wait();
        }
        for (U rank=1;rank<4;++rank)
            stamp((IP)link[PEERS+rank]+1024,code>0 ? ticket : -ticket);
        return code;
    }
    if (!until((IP)link[FEEDBACK]+1024,ticket,link[LIMIT])) return -10;
    return count;
}
FUNC void begin(Op queue,Op item,IP status,IP req,U ticket,U id,__gm__ L* trace) {
    sync_cache(status);
    if (status[0]==INVALID) return;
    if (item[1]==4 || item[1]==5) {
        replay::transfer(item,status,id);
        return;
    }
    Op link=(Op)item[15];
    I rc=0;
    if (link && link[MODE]==RECEIVE) rc=forward(link,id,false);
    if (!id) {
        U ack=0;
        if (link) {
            if (link[MODE]==PULL) {
                rc=distribute(link);
                if (rc>0) ack=rc;
            }
            if (link[MODE]==RECEIVE) {
                sync_cache((IP)item[13]);
                if (!agreement(link,0,rc>0)) rc=-11;
                trace[0]=GetSystemCycle();
            }
            record(link,0);
        }
        if (rc>=0) {
            sync_cache(status);
            dispatch(queue,item,status,req,ticket,ack);
            if (status[0]==RUN && item[13] && !accepts_shards(queue,item,status,req)) rc=-12;
        }
        if (link && link[MODE]==RECEIVE && !agreement(link,1,rc>=0 && status[0]==RUN))
            rc=-13;
        if (rc<0) { status[0]=INVALID; status[10]=rc; }
        sync_cache(status);
    }
    SyncAll<true>();
}
FUNC void end(Op queue,Op item,IP status,IP req,U id) {
    Op link=(Op)item[15];
    if (!link) return;
    if (!id) record(link,1);
    I rc=0;
    if (link[MODE]==SEND) {
        if (!id) make_header(link,queue,item,req,status);
        rc=forward(link,id,true,status[11]);
    } else if (link[MODE]==RECEIVE && !id) {
        // PP1 feedback must cover the commits on every TP rank.
        if (!agreement(link,2,status[0]==RUN)) rc=-14;
        else if (!link[RANK]) rc=reverse(link,true,status[1]);
    }
    if (!id) {
        if (rc<0) { status[0]=INVALID; status[10]=rc; }
        record(link,2);
        sync_cache(status);
    }
    SyncAll<true>();
}
}
