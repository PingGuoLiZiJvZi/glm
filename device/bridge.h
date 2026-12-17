#pragma once
#include "vector.h"

namespace glm::wire {
// Per-command descriptor. Both mappings address the same memfd pages,
// but their device addresses may differ. All offsets below are in I32.
constexpr U HEAD=1024, RETURN=2048, FLAGS=4096, DATA=32768;
constexpr U TILE=8192, SHARD=2565;
constexpr U READY=0, TAKEN=32, REPLY=64, DONE=96;
constexpr U SUMMARY=40*8;
enum Field { MODE, BASE, TICKET, PRIOR, PAYLOAD, HEADER, FEEDBACK, STATUS, LIMIT, RANK };
enum Direction { SEND=1, RECEIVE, PUSH, PULL };

DEV void stamp(IP ptr,I ticket) {
    auto mark=f(10000).ReinterpretCast<I>();
    Duplicate(mark,ticket,8); wait();
    DataCopy(gm(ptr),mark,8); wait();
}
DEV bool until(IP ptr,I ticket,L limit) {
    auto mark=f(10000).ReinterpretCast<I>();
    L start=GetSystemCycle();
    do {
        DataCopy(mark,gm(ptr),8); wait();
        if (mark.GetValue(0)==ticket && mark.GetValue(7)==ticket) return true;
    } while (GetSystemCycle()-start<limit);
    return false;
}
DEV void copy(IP dst,IP src,U words) {
    auto data=f().ReinterpretCast<I>();
    DataCopy(data,gm(src),words); wait();
    DataCopy(gm(dst),data,words); wait();
}
DEV I common(Op link,U id,I result) {
    IP state=(IP)link[STATUS]+SUMMARY;
    if (!id) stamp(state,result);
    SyncAll<true>();
    auto t=f(10000).ReinterpretCast<I>();
    DataCopy(t,gm(state),8); wait();
    return t.GetValue(0);
}
// A single header contains the actual request order. Its writer may
// not lap the reader, even if a later command names the same bank.
FUNC I forward(Op link,U id,bool send,U bank=0) {
    IP base=(IP)link[BASE], header=(IP)link[HEADER], payload=(IP)link[bank ? 10 : PAYLOAD];
    I ticket=link[TICKET], prior=link[PRIOR];
    I rows=0;
    if (!id) {
        if (send) {
            if (!until(base+TAKEN,prior,link[LIMIT]) ||
                (!link[RANK] && !until(base+DONE,prior,link[LIMIT]))) rows=-1;
        } else if (!until(base+READY,ticket,link[LIMIT])) rows=-2;
        if (!rows) {
            auto head=f().ReinterpretCast<I>();
            DataCopy(head,gm(send ? header : base+HEAD),1024); wait();
            rows=head.GetValue(2);
            if (head.GetValue(0)!=ticket-1 || rows<1 || rows>8192 ||
                head.GetValue(1)<1 || head.GetValue(1)>64) rows=-3;
            if (rows>0) {
                DataCopy(gm(send ? base+HEAD : header),head,1024); wait();
                if (send) stamp(base+READY,ticket);
            }
        }
    }
    rows=common(link,id,rows);
    if (rows<=0) return rows;
    const U words=(U(rows)*SHARD+7)&~7U;
    I code=0;
    for (U t=id;t*TILE<words;t+=AIV) {
        U start=t*TILE, n=words-start<TILE ? words-start : TILE;
        IP flag=base+FLAGS+t*8;
        if (send) {
            copy(base+DATA+start,payload+start,n);
            stamp(flag,ticket);
        } else {
            if (!until(flag,ticket,link[LIMIT])) { code=-4; break; }
            copy(payload+start,base+DATA+start,n);
        }
    }
    if (send) {
        SyncAll<true>();
        return rows;
    }
    IP state=(IP)link[STATUS];
    stamp(state+id*8,code);
    SyncAll<true>();
    if (!id) {
        auto flags=f().ReinterpretCast<I>();
        DataCopy(flags,gm(state),AIV*8); wait();
        for (U i=0;i<AIV;++i) if (flags.GetValue(i*8)) rows=-4;
        if (rows>0) stamp(base+TAKEN,ticket);
    }
    return common(link,id,rows);
}
// Only PP1 rank zero writes the return records. Only PP0 rank zero
// consumes them. The caller distributes locally before the next commit.
FUNC I reverse(Op link,bool send,U count) {
    IP base=(IP)link[BASE], ack=(IP)link[FEEDBACK];
    I ticket=link[TICKET];
    if (!count || count>64 || link[RANK]) return -5;
    if (send) {
        if (!until(base+DONE,I(link[PRIOR]),link[LIMIT])) return -6;
        copy(base+RETURN,ack,count*16);
        stamp(base+REPLY,ticket);
    } else {
        if (!until(base+REPLY,ticket,link[LIMIT])) return -7;
        auto records=f().ReinterpretCast<I>();
        DataCopy(records,gm(base+RETURN),count*16); wait();
        for (U i=0;i<count;++i) if (records.GetValue(i*16+1)!=ticket-1) return -8;
        DataCopy(gm(ack),records,count*16); wait();
        stamp(base+DONE,ticket);
    }
    return I(count);
}
FUNC void isolated(Op op,U id) {
    Op link=(Op)op[1];
    U mode=link[MODE];
    if (mode==SEND || mode==RECEIVE) forward(link,id,mode==SEND);
    else if (!id) stamp((IP)link[STATUS]+SUMMARY,reverse(link,mode==PUSH,op[2]));
}
}
