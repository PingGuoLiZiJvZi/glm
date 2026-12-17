// A standalone CPU replay of the two halves followed by WholeReduceSum.
// Build with -ffp-contract=off. No GEMM, FMA or cross-thread reduction.
#include <algorithm>
#include <arm_neon.h>

namespace {
inline float dot(const float* q, const float* key) {
    float32x4_t x[16];
    #pragma GCC unroll 16
    for (int j=0; j<16; ++j) {
        int k=j*4;
        auto left = vmulq_f32(vld1q_f32(q+k), vld1q_f32(key+k));
        auto right = vmulq_f32(vld1q_f32(q+k+64), vld1q_f32(key+k+64));
        x[j]=vaddq_f32(left,right);
    }
    #pragma GCC unroll 8
    for (int j=0; j<8; ++j) x[j]=vpaddq_f32(x[j*2],x[j*2+1]);
    #pragma GCC unroll 4
    for (int j=0; j<4; ++j) x[j]=vpaddq_f32(x[j*2],x[j*2+1]);
    auto a=vpaddq_f32(x[0],x[1]);
    auto b=vpaddq_f32(x[2],x[3]);
    auto c=vpaddq_f32(a,b);
    auto d=vpaddq_f32(c,c);
    return vgetq_lane_f32(vpaddq_f32(d,d),0);
}
}

extern "C" void glm_pool_scores(const float* queries, const float* keys, float* out,
                                int n, int history, int stride, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int start=0; start<stride; start+=32) {
        for (int row=0; row<n; ++row) {
            const int end=std::min(start+32,(history+row+1)/4);
            for (int i=start; i<end; ++i)
                out[row*stride+i]=dot(queries+row*128,keys+i*128);
        }
    }
}
