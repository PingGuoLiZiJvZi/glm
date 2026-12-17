#pragma once
#include "kernel_operator.h"

namespace glm {
using namespace AscendC;
using U = uint32_t;
using I = int32_t;
using L = uint64_t;
using BF = bfloat16_t;
using Ptr = __gm__ BF*;
using IP = __gm__ I*;
using FP = __gm__ float*;
using Op = __gm__ const L*;
constexpr U AIC=20, AIV=40, H=4096;
#define DEV __aicore__ inline
#define FUNC static __aicore__ __attribute__((noinline))
// One complete group of 40 output panels for each 128 input rows.
DEV U tp_prefix(U rows) { return rows>=1024 ? rows/512*128 : 0; }
DEV U expert_prefix(U tiles) { return 3*tiles/4; }
template<class T> DEV GlobalTensor<T> gm(__gm__ T* ptr) {
    GlobalTensor<T> a;
    a.SetGlobalBuffer(ptr);
    return a;
}
}
