#pragma once
#include "boundary.h"
#include "control.h"
#include "exchange.h"
#include "mhc.h"

namespace glm {
constexpr U VOCAB_PART=38720;

// Local replay presents the same header and request order as the sender.
// Validate these before writing the first layer's persistent state.
DEV bool accepts_shards(Op queue,Op cmd,IP status,IP req) {
    IP header=(IP)cmd[13];
    if (!header || !cmd[14] || U(header[0])!=cmd[12] || header[1]!=status[1]
            || header[2]!=status[2] || header[3]!=status[5] || U(header[4])>1) return false;
    for (U i=0;i<U(header[1]);++i) {
        IP row=header+8+i*12, q=req+i*8;
        IP owner=(IP)queue[2]+q[7]*32;
        for (U k=0;k<4;++k) if (row[k]!=owner[8+k]) return false;
        if (row[4]!=q[0] || row[5]!=q[1] || row[6]!=q[2] ||
                row[7]!=q[4] || row[8]!=q[5] || row[9]!=q[6]) return false;
    }
    status[18]=header[4];
    return true;
}

// Inverse of publish(). A field is partitioned across *flattened* values,
// not into quarters of each row. Each FP32 field has just one writer so
// even one-row batches never share a partial DMA block between writers.
FUNC void unpack_shards(Op op,U rows,U id,U bank) {
    U n=rows*128;
    for (U j=0;j<4;++j) {
        U rank=(j+id)%4;
        Ptr src=(Ptr)op[5+rank+4*bank];
        Ptr out=id<8 ? (Ptr)op[1]+(8*rank+id)*n
                     : (Ptr)op[2]+(32*rank+id-8)*n;
        boundary_bulk(src+id*n,out,n);
        FP meta=(FP)(src+AIV*n);
        if (id==0) boundary_fp(meta,(FP)op[3]+rank*rows,rows);
        if (id==1) boundary_fp(meta+rows,(FP)op[4]+rank*4*rows,4*rows);
    }
}

DEV bool needs_sample(IP q) {
    return (q[4] || q[5]) && U(q[2]+q[1])<MAX_CONTEXT;
}

DEV U sample_count(IP req,U count) {
    U y=0;
    for (U i=0;i<count;++i) y+=needs_sample(req+i*8);
    return y;
}

// hc_post produces four rounded BF16 residuals. Keep their FP32 expansion
// in UB for the mean, round the mean once, then apply the final RMSNorm.
FUNC void final_hidden(Op op,U rows,U id,IP req,U count) {
    for (U r=id;r<rows;r+=AIV) {
        hc_post(op,r);
        auto x=f(),y=f(4*H),tmp=f(5*H),norm=f(6*H),mean=f(33312);
        Add(y,x,x[H],H); v();
        Add(y,y,x[2*H],H); v();
        Add(y,y,x[3*H],H); v();
        Muls(y,y,0.25f,H); v();
        round_bf(y,H);
        Mul(tmp,y,y,H); v();
        ReduceSum(mean,tmp,f(46080),H); v();
        float inv=hc_inv_rms(mean,1.f/H);
        load(norm,(Ptr)op[8],H);
        Muls(y,y,inv,H); v();
        Mul(y,y,norm,H); v();
        store((Ptr)op[9]+r*H,y,H);
        U sample=0;
        for (U j=0;j<count;++j) {
            IP q=req+8*j;
            if (!needs_sample(q)) continue;
            if (U(q[0]+q[1]-1)==r) {
                DataCopy(gm((Ptr)op[5]+sample*H),bf(),H);
                wait();
                break;
            }
            ++sample;
        }
    }
}

DEV void winner(F a,U n,float& score,I& token) {
    for (U i=0;i<n;++i) {
        float value=a.GetValue(8*i);
        I index=a.ReinterpretCast<I>().GetValue(8*i+1);
        if (value>score || (value==score && index<token)) {
            score=value;
            token=index;
        }
    }
}

DEV void put_winner(FP dst,float score,I index) {
    auto a=f(16384);
    Duplicate(a,0.f,8); fence<HardEvent::V_S>();
    a.SetValue(0,score);
    a.ReinterpretCast<I>().SetValue(1,index);
    fence<HardEvent::S_MTE3>();
    DataCopy(gm(dst),a,8); wait();
}

// Each rank reduces its vocabulary slice in order. A short decode can
// distribute one row across the 40 AIVs. No padded vocabulary entries.
FUNC void local_top(Op op,U y,U id) {
    if (!y) return;
    U stripes=y<AIV ? AIV/y : 1;
    for (U job=id;job<stripes*y;job+=AIV) {
        U row=job/stripes, stripe=job%stripes;
        U start=(VOCAB_PART/64*stripe/stripes)*64;
        U end=(VOCAB_PART/64*(stripe+1)/stripes)*64;
        float best=-3.40282346e38f;
        I index=154880;
        for (U col=start;col<end;col+=4096) {
            U len=end-col<4096 ? end-col : 4096;
            load(f(),(Ptr)op[1]+row*VOCAB_PART+col,len);
            auto pair=f(8192);
            ReduceMax(pair,f(),f(12288),I(len),true);
            wait();
            float value=pair.GetValue(0);
            I token=op[4]*VOCAB_PART+col+pair.ReinterpretCast<I>().GetValue(1);
            if (value>best || (value==best && token<index)) {
                best=value;
                index=token;
            }
        }
        put_winner((FP)op[2]+job*8,best,index);
    }
    SyncAll<true>();
    for (U row=id;row<y;row+=AIV) {
        DataCopy(f(),gm((FP)op[2]+row*stripes*8),stripes*8);
        wait();
        float best=-3.40282346e38f;
        I token=154880;
        winner(f(),stripes,best,token);
        put_winner((FP)op[3]+row*8,best,token);
    }
}

// Single writer per feedback entry. The local scheduler consumes exactly
// the entries published to the sender. Rebuilds and nonfinal blocks ACK
// position without allocating a sample row.
FUNC void feedback_top(Op op,U y,U id,IP req,U count,Op queue,Op cmd,IP status) {
    if (y) barrier(op,id,0);
    IP result=(IP)cmd[14];
    for (U i=id;i<count;i+=AIV) {
        IP q=req+i*8, owner=(IP)queue[2]+q[7]*32;
        I token=-1;
        U end=q[2]+q[1];
        if (needs_sample(q)) {
            U row=sample_count(req,i);
            for (U peer=0;peer<4;++peer)
                DataCopy(f(peer*8),gm((FP)op[6+peer]+row*8),8);
            wait();
            float score=-3.40282346e38f;
            token=154880;
            winner(f(),4,score,token);
        }
        bool done=end+U(token>=0)==MAX_CONTEXT || token==154820 || token==154827 || token==154829;
        auto a=f().ReinterpretCast<I>();
        Duplicate(a,I(0),16); fence<HardEvent::V_S>();
        a.SetValue(0,q[7]); a.SetValue(1,I(cmd[12])); a.SetValue(2,I(end));
        a.SetValue(3,I(done)); a.SetValue(4,token);
        for (U k=0;k<4;++k) a.SetValue(5+k,owner[8+k]);
        fence<HardEvent::S_MTE3>();
        DataCopy(gm(result+i*16),a,16); wait();
    }
    SyncAll<true>();
    if (!id) {
        sync_cache(result);
        Scheduler s{queue,(IP)queue[2],(IP)queue[4],(IP)queue[5],(IP)queue[6],
                    U(queue[8]),U(queue[9]),U(cmd[3])};
        if (!s.feedback(result,count,op[10]!=0)) status[0]=INVALID;
        status[6]=s.counter[0]; status[7]=s.counter[1]; status[8]=s.counter[2];
        status[15]=count; status[16]=y; status[17]=cmd[12];
        sync_cache(status);
    }
}
}
