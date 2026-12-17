// Exact CPU reference projection. See README.md for the shapes and cost model.
#include <algorithm>
#include <arm_neon.h>
#include <cstdint>

namespace {
constexpr int MB = 128, NB = 32, KB = 512;

template<int M>
void small(const int8_t* x, const int8_t* w, int32_t* y, int k, int n, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int col = 0; col < n; col += 4) {
        int32x4_t acc[M][4] = {};
        for (int i = 0; i < k; i += 16) {
            int8x16_t weights[4];
            #pragma GCC unroll 4
            for (int b = 0; b < 4; ++b)
                weights[b] = vld1q_s8(w + (col+b)*k+i);
            #pragma GCC unroll 4
            for (int row = 0; row < M; ++row) {
                auto a = vld1q_s8(x + row*k+i);
                #pragma GCC unroll 4
                for (int b = 0; b < 4; ++b)
                    acc[row][b] = vdotq_s32(acc[row][b], weights[b], a);
            }
        }
        #pragma GCC unroll 4
        for (int row = 0; row < M; ++row) {
            auto lo = vpaddq_s32(acc[row][0], acc[row][1]);
            auto hi = vpaddq_s32(acc[row][2], acc[row][3]);
            vst1q_s32(y + row*n+col, vpaddq_s32(lo, hi));
        }
    }
}

// [4,K] -> [K/4,4,4] in bytes. Each SDOT lane holds four adjacent K items.
inline void pack4(const int8_t* src, int8_t* dst, int stride, int k, int rows = 4) {
    for (int i = 0; i < k; i += 16) {
        int32x4x4_t data;
        #pragma GCC unroll 4
        for (int r = 0; r < 4; ++r) {
            data.val[r] = r < rows ? vreinterpretq_s32_s8(vld1q_s8(src+r*stride+i))
                                   : vdupq_n_s32(0);
        }
        vst4q_s32(reinterpret_cast<int32_t*>(dst+4*i), data);
    }
}

inline void tile(const int8_t* a, const int8_t* b, int32_t* y, int k, int n, bool add) {
    int32x4_t acc[8][2];
    #pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        acc[i][0] = add ? vld1q_s32(y+i*n) : vdupq_n_s32(0);
        acc[i][1] = add ? vld1q_s32(y+i*n+4) : vdupq_n_s32(0);
    }
    for (int i = 0; i < k*4; i += 16) {
        auto a0 = vld1q_s8(a+i);
        auto a1 = vld1q_s8(a+k*4+i);
        auto b0 = vld1q_s8(b+i);
        auto b1 = vld1q_s8(b+k*4+i);
        #pragma GCC unroll 4
        for (int r = 0; r < 4; ++r) {
            acc[r][0] = vdotq_laneq_s32(acc[r][0], b0, a0, r);
            acc[r][1] = vdotq_laneq_s32(acc[r][1], b1, a0, r);
            acc[4+r][0] = vdotq_laneq_s32(acc[4+r][0], b0, a1, r);
            acc[4+r][1] = vdotq_laneq_s32(acc[4+r][1], b1, a1, r);
        }
    }
    #pragma GCC unroll 8
    for (int i = 0; i < 8; ++i) {
        vst1q_s32(y+i*n, acc[i][0]);
        vst1q_s32(y+i*n+4, acc[i][1]);
    }
}
}  // namespace

// The caller supplies x[M,K], w[N,K], y[ceil8(M),N], scratch[ceil8(M),K].
// All sizes are element counts. Accumulation over K stays on a single thread.
extern "C" void glm_int_mm(const int8_t* x, const int8_t* w, int32_t* y, int8_t* scratch,
                           int m, int k, int n, int threads) {
    switch (m) {
        case 1: return small<1>(x, w, y, k, n, threads);
        case 2: return small<2>(x, w, y, k, n, threads);
        case 3: return small<3>(x, w, y, k, n, threads);
        case 4: return small<4>(x, w, y, k, n, threads);
    }
    const int padded = (m+7)/8*8;
    #pragma omp parallel num_threads(threads)
    {
        alignas(64) int8_t packed[NB*KB];
        #pragma omp for collapse(2) schedule(static)
        for (int t = 0; t < k; t += KB) {
            for (int row = 0; row < padded; row += 4) {
                int depth = std::min(KB, k-t);
                pack4(x + std::min(row, m-1)*k + t, scratch + t*padded + row*depth,
                      k, depth, m-row);
            }
        }
        #pragma omp for collapse(2) schedule(static)
        for (int col = 0; col < n; col += NB) {
            for (int row = 0; row < padded; row += MB) {
                const int width = std::min(NB, n-col);
                const int height = std::min(MB, padded-row);
                for (int t = 0; t < k; t += KB) {
                    int depth = std::min(KB, k-t);
                    for (int j = 0; j < width; j += 4)
                        pack4(w+(col+j)*k+t, packed+j*depth, k, depth);
                    for (int i = 0; i < height; i += 8) {
                        auto a = scratch+t*padded+(row+i)*depth;
                        for (int j = 0; j < width; j += 8)
                            tile(a, packed+j*depth, y+(row+i)*n+col+j, depth, n, t!=0);
                    }
                }
            }
        }
    }
}
