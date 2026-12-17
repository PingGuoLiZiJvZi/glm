#pragma once
#include "vector.h"

namespace glm {
// Exact round-to-even integer result of FP32 x / FP32(amax/127) for
// BF16 inputs. Vector Div alone can turn 63.5 into 63.499996. With m
// the maximum's 8-bit significand, only |x|=amax/2 can be on a tie
// unless m=254 (then the inverse is a power of two). Select the side
// of this tie using the exact FP32 scale significand. See test_quant.py.
union Bits { float value; U bits; };
DEV float quant_multiplier(float high) {
    Bits a;
    a.value = high;
    U exponent = a.bits >> 23;
    U m = 128 + ((a.bits >> 16) & 127);
    U num = m << (m >= 254 ? 22 : 23);
    U den = (num + 63) / 127;
    I error = I(den*127) - I(num);
    // FP32 half-ulp below 63.5 is 2^-19.
    bool down = error*262144 > I(den);
    U numerator = 127U << (m>254 ? 25 : 24);
    U mantissa = down ? numerator/m - 1 : (numerator+m-1)/m;
    U inv_exponent = 260 - exponent - (m>254);
    a.bits = ((inv_exponent-1)<<23) + mantissa;
    return a.value;
}

// x BF16, ints INT8, scale is one padded 32-byte line per row.
DEV void quant(F x, __gm__ int8_t* ints, FP scale, U n) {
    auto tmp = f(16384), s = f(24576), a = f(20480);
    auto acc = tmp.ReinterpretCast<I>();
    auto halves = bf().ReinterpretCast<half>();
    auto result = f(28672).ReinterpretCast<int8_t>();
    Abs(tmp, x, n); v();
    ReduceMax(s, tmp, a, n); v();
    float high = scalar(s);
    float factor = high == 0.f ? 1.f : high / 127.f;
    Duplicate(s, factor, 8); v();
    fence<HardEvent::V_MTE3>();
    DataCopy(gm(scale), s, 8);
    if (high >= 0x1p-119f) {
        Muls(x, x, quant_multiplier(high), n); v();
    } else {
        Duplicate(a, factor, n); v();
        Div(x, x, a, n); v();
    }
    // Round while still FP32. Converting through FP16 first changes ties.
    Cast(acc, x, RoundMode::CAST_RINT, n); v();
    Cast(x, acc, RoundMode::CAST_NONE, n); v();
    Cast(halves, x, RoundMode::CAST_NONE, n); v();
    Cast(result, halves, RoundMode::CAST_NONE, n);
    fence<HardEvent::V_MTE3>();
    DataCopy(gm(ints), result, n);
    wait();
}

FUNC void quant_input(Op op, U rows, U id) {
    U k = op[4];
    for (U r = id; r < rows; r += AIV) {
        load(f(), (Ptr)op[1] + r*k, k);
        quant(f(), (__gm__ int8_t*)op[2] + r*k, (FP)op[3] + r*8, k);
    }
}

DEV void dequant(F x, IP acc, FP channels, FP token, U n) {
    auto tmp = f(16384).ReinterpretCast<I>();
    auto scales = f(20480), line = f(24576);
    DataCopy(tmp, gm(acc), n);
    DataCopy(scales, gm(channels), n);
    DataCopy(line, gm(token), 8);
    wait();
    float a = line.GetValue(0);
    Cast(x, tmp, RoundMode::CAST_NONE, n); v();
    Mul(x, x, scales, n); v();
    Muls(x, x, a, n); v();
    round_bf(x, n);
    wait();
}

DEV void activate_pair(IP p, FP scales, FP token, U n) {
    auto g = f(), u = f(4096), s = f(8192);
    dequant(g, p, scales, token, n);
    dequant(u, p+n, scales+n, token, n);
    Mins(g, g, 10.f, n); v();
    Maxs(u, u, -10.f, n); v();
    Mins(u, u, 10.f, n); v();
    sigmoid(s, g, n);
    Mul(g, g, s, n); v();
    Mul(g, g, u, n); v();
    round_bf(g, n);
}

// Inputs [M,2N] with gate first. Output is the quantized local down input.
FUNC void swiglu(Op op, U rows, U id) {
    U n = op[6];
    for (U r=id; r<rows; r+=AIV) {
        IP p = (IP)op[1]+r*2*n;
        FP scales = (FP)op[2], token = (FP)op[3]+8*r;
        activate_pair(p, scales, token, n);
        auto g = f();
        quant(g, (__gm__ int8_t*)op[4] + r*n, (FP)op[5] + r*8, n);
    }
}

FUNC void output_bf(Op op, U rows, U id) {
    U n = op[5];
    for (U r=id; r<rows; r+=AIV) {
        dequant(f(), (IP)op[1]+r*n, (FP)op[2], (FP)op[3]+8*r, n);
        store((Ptr)op[4]+r*n, f(), n);
    }
}

DEV void latent_rms(F x, Ptr weight, Ptr out, U width) {
    auto w = f(4096), tmp = f(8192), rms = f(48000);
    load(w, weight, width);
    Mul(tmp,x,x,width); v();
    ReduceSum(rms,tmp,f(46080),width); v();
    Muls(rms,rms,(width==512 ? 1.f/512.f : 1.f/1536.f),1); v();
    Adds(rms,rms,1.e-5f,1); v();
    Sqrt(rms,rms,1); v();
    Muls(x,x,1.f/scalar(rms),width); v();
    Mul(x,x,w,width); v();
    store(out,x,width);
}

FUNC void latent(Op op, U rows, U id) {
    for (U i=id; i<rows; i+=AIV) {
        dequant(f(),(IP)op[1]+i*2048,(FP)op[2],(FP)op[3]+i*8,2048);
        latent_rms(f(),(Ptr)op[4],(Ptr)op[6]+i*1536,1536);
        latent_rms(f(1536),(Ptr)op[5],(Ptr)op[7]+i*512,512);
    }
}
}
