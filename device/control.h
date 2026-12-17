#pragma once
#include "vector.h"
#include "knee.h"

namespace glm {
// Session descriptor: commands[ring,16] i64, ring, owners[cap,32] i32,
// capacity, counters, free pages, shared page table, input ids, slot limit,
// page limit, completion[ring,32], max rows. One writer per rank.
// Owner: state,slot,position,prompt,rebuild,stop,pending,batch,rid lo/hi,
// generation lo/hi,token address lo/hi,token capacity,delivered,order.
// Commands: ticket,kind,trace,candidates,feedback,count,row limit,curve,
// release epoch,ack bits,request rows,status,batch ID. All addresses 64-bit.
constexpr U READY=1, FLIGHT=2, DONE=3, RELEASING=4, REJECTED=5;
constexpr U RUN=1, IDLE=2, BLOCKED=3, RELEASE=4, DRAINED=5, EXIT=6, INVALID=7;
constexpr U MAX_CONTEXT=1048576;
DEV U pages_for(U length) { return (length+127)/128; }
DEV IP tokens(IP p) { return (IP)(L(U(p[12])) | (L(U(p[13]))<<32)); }
DEV void sync_cache(IP p) {
    dcci(p, cache_line_t::ENTIRE_DATA_CACHE, dcci_dst_t::CACHELINE_OUT);
}

struct Scheduler {
    Op session;
    IP owner, counter, free, pages;
    U slots, max_pages, offered;
    DEV IP get(U i) { return owner+i*32; }
    DEV void reclaim(IP p, bool suspend, bool bulk=false) {
        U s=p[1], n=pages_for(p[2]);
        U done=0;
        if (bulk && n>=512) {
            // Both resident feedback paths. Reverse the complete groups so subsequent
            // allocations pop exactly the same physical pages as the scalar loop.
            done=n/8*8;
            auto values=f(), reverse=f(8192);
            auto offset=f(16384).ReinterpretCast<I>();
            sync_cache(pages);
            DataCopy(values.ReinterpretCast<I>(),gm(pages+s*8192),done);
            CreateVecIndex(offset,I(1)-I(done),done); v();
            Muls(offset,offset,I(-4),done); v();
            fence<HardEvent::MTE2_V>();
            Gather(reverse,values,offset.ReinterpretCast<U>(),0U,done);
            fence<HardEvent::V_MTE3>();
            U next=U(counter[0])-done;
            DataCopyPad(gm(free+next),reverse.ReinterpretCast<I>(),
                        DataCopyExtParams{1,done*4,0,0,0});
            wait();
            sync_cache(free);
            counter[0]=next;
        }
        for (U j=done;j<n;++j) free[--counter[0]]=pages[s*8192+j];
        counter[32+s]=0;
        --counter[1];
        if (suspend) {
            if (!p[4]) p[4]=p[2];
            p[2]=0;
        }
        p[0]=suspend ? 0 : DONE;
        p[1]=-1;
    }

    // Validate a complete feedback group before committing any row.
    DEV bool feedback(IP a,U n,bool bulk=false) {
        if (!n) return true;
        if (n>64 || !counter[2]) return false;
        U batch=a[1], pending=0;
        // Boundary lifetime is independent of the command ring. A skipped
        // ticket, or an ACK for the newer batch first, must not free its peer.
        U mask=counter[7], bank=(mask&1) && U(counter[8])==batch ? 0 : 1;
        if (!(mask&(1U<<bank)) || U(counter[8+bank])!=batch) return false;
        for (U i=0;i<offered;++i) {
            IP p=get(i);
            if (p[0]==FLIGHT && U(p[7])==batch) ++pending;
        }
        if (pending!=n) return false;
        for (U i=0;i<n;++i) {
            IP f=a+i*16;
            if (U(f[0])>=offered || U(f[1])!=batch) return false;
            IP p=get(f[0]);
            for (U j=0;j<i;++j) if (f[0]==a[j*16]) return false;
            if (p[0]!=FLIGHT || p[7]!=f[1] || p[6]!=f[2] || U(f[3])>1) return false;
            for (U j=0;j<4;++j) if (f[5+j]!=p[8+j]) return false;
            bool sample=!p[4] && p[6]>=p[3] && U(p[6])<MAX_CONTEXT;
            if (sample ? (U(f[4])>=154880 || p[6]>=p[14]) : f[4]!=-1) return false;
        }
        for (U i=0;i<n;++i) {
            IP f=a+i*16, p=get(f[0]);
            p[0]=READY;
            p[2]=p[6];
            p[6]=0;
            if (p[2]==p[4]) p[4]=0;
            if (f[4]>=0) {
                tokens(p)[p[2]]=f[4];
                ++p[15];
            }
            if (f[3] || p[2]==MAX_CONTEXT || p[15]>=p[5]) reclaim(p,false,bulk);
        }
        --counter[2];
        counter[7]=mask^(1U<<bank);
        return true;
    }

    DEV U pressure(U gap) {
        if (counter[2] || !gap || gap>128) return BLOCKED;
        auto prev=f(2048).ReinterpretCast<I>();
        for (U j=0;j<gap;++j) prev.SetValue(j,-1);
        prev.SetValue(0,-2);
        U best=0xffffffff, last=0, sum=0;
        for (U i=0;i<offered;++i) {
            IP p=get(i);
            U amount=pages_for(p[2]);
            if (p[0]!=READY || !amount || amount>=best) continue;
            for (I j=I(gap)-1;j>=0;--j) {
                if (prev.GetValue(j)==-1) continue;
                U next=j+amount;
                if (next>=gap) {
                    if (next<best) { best=next; last=i; sum=j; }
                } else if (prev.GetValue(next)==-1) prev.SetValue(next,i);
            }
        }
        if (best==0xffffffff) return BLOCKED;
        get(last)[0]=RELEASING;
        while (sum) {
            U i=prev.GetValue(sum);
            get(i)[0]=RELEASING;
            sum-=pages_for(get(i)[2]);
        }
        counter[3]=++counter[4];
        counter[5]=0;
        return RELEASE;
    }

    DEV U decide(Op cmd, IP status, IP req,U incoming=0) {
        U kind=cmd[1], n=cmd[3];
        if (n>session[3] || n<U(counter[6]) || !kind || kind>3) return INVALID;
        // Process feedback against the previous owner set before checking
        // new generations. A completed request may be replaced this round.
        offered=counter[6];
        if (!feedback((IP)cmd[4],incoming ? incoming : cmd[5],incoming!=0)) return INVALID;
        offered=n;
        for (U i=counter[6];i<n;++i) {
            IP p=get(i);
            if (!p[3] || U(p[3])>MAX_CONTEXT || p[14]<p[3] || p[5]<=0) {
                p[0]=REJECTED;
                continue;
            }
            for (U j=0;j<i;++j) {
                IP q=get(j);
                if (p[8]==q[8] && p[9]==q[9] && (q[0]!=DONE ||
                    U(p[11])<U(q[11]) || (p[11]==q[11] && U(p[10])<=U(q[10]))))
                    return INVALID;
            }
        }
        counter[6]=n;
        if (cmd[8]) {
            if (cmd[8]!=U(counter[3]) || (U(counter[5])&U(cmd[9])) || cmd[9]>3) return INVALID;
            counter[5]|=cmd[9];
            if (counter[5]==3) {
                for (U i=0;i<n;++i) if (get(i)[0]==RELEASING) reclaim(get(i),true);
                counter[3]=0;
            }
        }
        if (counter[3]) return RELEASE;
        if (kind>=2) return counter[2] ? BLOCKED : kind==3 ? EXIT : DRAINED;
        if (counter[2]>=2) return BLOCKED;
        U limit=cmd[6]<session[11] ? cmd[6] : session[11];
        // PP1 may already have committed one batch while the sender has
        // another batch in flight. Local readiness alone cannot schedule
        // rows for which the sender has not published a boundary.
        IP header=(IP)cmd[13];
        if (header && (header[1]<=0 || header[1]>64 || U(header[1])>n))
            return INVALID;
        U count=0, total=0, decode=0, active=counter[1], growth=0;
        U available=max_pages-counter[0];
        // Decode first. Then active prompt blocks, new prompts and rebuilds.
        for (U pass=0;pass<4;++pass) {
            for (U i=0;i<n && count<64 && total<limit;++i) {
                IP p=get(i);
                if (p[0]!=0 && p[0]!=READY) continue;
                bool live=p[0]==READY;
                U pos=p[2], end=p[4] ? p[4] : p[3];
                bool d=live && !p[4] && pos>=end;
                if (pass!=(d ? 0 : live ? 1 : p[4] ? 3 : 2)) continue;
                if (!live && active>=slots) continue;
                if (header && n>U(header[1])) {
                    if (count>=U(header[1])) break;
                    IP next=header+8+count*12;
                    if (next[0]!=p[8] || next[1]!=p[9] ||
                        next[2]!=p[10] || next[3]!=p[11]) continue;
                }
                U rows=d ? 1 : end-pos;
                if (rows>limit-total) rows=limit-total;
                // Evicting and rebuilding this same owner cannot make its
                // next page fit. Preserve the committed prefix and wait.
                if (live && pos==max_pages*128) return BLOCKED;
                if (!d) {
                    U room=(available-growth+pages_for(pos))*128-pos;
                    if (rows>room) rows=room;
                    if (!rows) {
                        if (!total && live) return pressure(1);
                        break;
                    }
                }
                if (!rows || pos+rows>MAX_CONTEXT) return INVALID;
                IP q=req+8*count;
                q[0]=total; q[1]=rows; q[2]=pos; q[3]=p[1];
                q[4]=d; q[5]=!d && !p[4] && pos+rows==end;
                q[6]=d ? 0 : pos; q[7]=i;
                growth+=pages_for(pos+rows)-pages_for(pos);
                total+=rows;
                ++count;
                if (d) ++decode;
                if (!live) ++active;
            }
            if (growth>available) return pressure(growth-available);
        }
        status[4]=total;
        if (!total) return counter[2] ? BLOCKED : IDLE;
        const U batch=cmd[12], mask=counter[7], bank=mask&1;
        if (mask>=3 || (counter[13] && batch<=U(counter[12]))) return INVALID;
        U target=choose_rows(decode,total,(IP)cmd[7]);
        U used=0, y=0;
        for (U j=0;j<count;++j) {
            IP q=req+8*j;
            if (U(q[0])>=target) break;
            if (U(q[0]+q[1])>target) { q[1]=target-q[0]; q[5]=0; }
            IP p=get(q[7]);
            if (!p[0]) {
                U slot=0;
                while (slot<slots && counter[32+slot]) ++slot;
                if (slot>=slots) return INVALID;
                counter[32+slot]=1;
                ++counter[1];
                q[3]=slot;
                p[1]=slot;
            }
            p[6]=p[2]+q[1];
            p[0]=FLIGHT;
            p[7]=cmd[12];
            for (U k=pages_for(p[2]);k<pages_for(p[6]);++k) {
                if (U(counter[0])>=max_pages) return INVALID;
                pages[p[1]*8192+k]=free[counter[0]++];
            }
            if ((q[4]||q[5]) && U(p[6])<MAX_CONTEXT) ++y;
            ++used;
        }
        ++counter[2];
        counter[7]=mask|(1U<<bank);
        counter[8+bank]=batch;
        counter[10+bank]=status[13];
        counter[12]=batch;
        counter[13]=1;
        status[11]=bank; status[12]=batch; status[14]=10260*target;
        status[1]=used; status[2]=target; status[3]=decode; status[5]=y;
        return RUN;
    }
};

FUNC void dispatch(Op session,Op cmd,IP status,IP req,U ticket,U incoming=0) {
    Scheduler s{session,(IP)session[2],(IP)session[4],(IP)session[5],(IP)session[6],
                U(session[8]),U(session[9]),0};
    status[11]=-1; status[12]=-1; status[13]=ticket; status[14]=0;
    status[0]=s.decide(cmd,status,req,incoming);
    status[6]=s.counter[0]; status[7]=s.counter[1]; status[8]=s.counter[2];
    status[9]=s.counter[3];
    sync_cache(status);
}

FUNC void copy_tokens(Op session, IP req,U count,U id) {
    IP dst=(IP)session[7], owner=(IP)session[2];
    for (U i=id;i<count;i+=AIV) {
        IP row=req+i*8;
        auto src=gm(tokens(owner+row[7]*32)+row[2]);
        DataCopyExtParams params{1,U(row[1])*4,0,0,0};
        DataCopyPad(f().ReinterpretCast<I>(),src,params,DataCopyPadExtParams<I>{false,0,0,0});
        fence<HardEvent::MTE2_MTE3>();
        auto y=gm(dst+row[0]);
        DataCopyPad(y,f().ReinterpretCast<I>(),params);
        wait();
    }
}
}
