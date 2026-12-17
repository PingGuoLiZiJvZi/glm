// Ordered GLM KDA recurrence, CPU oracle only. Build without FP contraction.
//
// For [128,16,128] on Kunpeng-920 the eight-thread PyTorch loop measured
// 135.39 ms. Per token, 7*16*128^2 = 1.84 MFLOP. At one 4-lane arithmetic
// instruction/core/cycle, eight 2.6 GHz cores give a 22 us compute equivalent.
// The 32 KiB [64,128] state slab fits in 64 KiB L1d with Q, K, V and decay.
// Two read/modify/write passes cost 4 MiB of L1 traffic/token for all heads.
// Including two vector loads per state load gives ~8 MiB, or 25 us at one
// 16-byte transfer/core/cycle. Even at 1/4 issue rates their sum is <200 us
// versus the observed 1058 us/token. Each worker owns independent V rows
// through the whole chunk, with a single parallel join instead of per-token
// operator dispatch and no reductions or state transfers across threads.
#include <arm_neon.h>
#include <cstdint>

namespace {
constexpr int D = 128, H = 16, VBLOCK = 64;

// First half plus second half, then adjacent FP32 pairs at each level.
// A contraction in either the outer product or the dot changes later tokens.
template<bool Update>
inline float transform(float* state, const float* multiplier, float delta,
                       const float* vector) {
    float32x4_t sums[16];
    #pragma GCC unroll 16
    for (int j = 0; j < 16; ++j) {
        int i = j * 4;
        auto s0 = vld1q_f32(state + i);
        auto s1 = vld1q_f32(state + i + 64);
        auto m0 = vld1q_f32(multiplier + i);
        auto m1 = vld1q_f32(multiplier + i + 64);
        if constexpr (Update) {
            s0 = vaddq_f32(s0, vmulq_n_f32(m0, delta));
            s1 = vaddq_f32(s1, vmulq_n_f32(m1, delta));
        } else {
            s0 = vmulq_f32(s0, m0);
            s1 = vmulq_f32(s1, m1);
        }
        vst1q_f32(state + i, s0);
        vst1q_f32(state + i + 64, s1);
        auto lo = vmulq_f32(s0, vld1q_f32(vector + i));
        auto hi = vmulq_f32(s1, vld1q_f32(vector + i + 64));
        sums[j] = vaddq_f32(lo, hi);
    }
    #pragma GCC unroll 8
    for (int j = 0; j < 8; ++j)
        sums[j] = vpaddq_f32(sums[2*j], sums[2*j+1]);
    #pragma GCC unroll 4
    for (int j = 0; j < 4; ++j)
        sums[j] = vpaddq_f32(sums[2*j], sums[2*j+1]);
    auto a = vpaddq_f32(sums[0], sums[1]);
    auto b = vpaddq_f32(sums[2], sums[3]);
    auto c = vpaddq_f32(a, b);
    auto last = vpadd_f32(vget_low_f32(c), vget_high_f32(c));
    return vget_lane_f32(vpadd_f32(last, last), 0);
}
}  // namespace

extern "C" void glm_recurrent(const float* q, const float* k, const float* v,
                              const float* beta, const float* decay,
                              float* state, float* output, int rows, int threads,
                              int64_t q_stride, int64_t k_stride, int64_t v_stride) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int block = 0; block < H*D/VBLOCK; ++block) {
        const int h = block / (D/VBLOCK);
        const int row = block * VBLOCK;
        for (int t = 0; t < rows; ++t) {
            const float* key = k + t*k_stride + h*D;
            const float* query = q + t*q_stride + h*D;
            const float* forget = decay + (t*H+h)*D;
            const float gate = beta[t*H+h];
            for (int i = row; i < row+VBLOCK; ++i) {
                float* s = state + i*D;
                float pred = transform<false>(s, forget, 0, key);
                float delta = (v[t*v_stride+i] - pred) * gate;
                output[t*H*D+i] = transform<true>(s, key, delta, query);
            }
        }
    }
}
