// Independent CPU attention replay on Kunpeng-920. No FP contraction except
// the single explicit denominator FMA. Exp is provided by the caller.
//
// Eight CPU threads, N=32, history=4096, seed 5300, torch.exp. The original
// check_dsa._attention took 552 ms and 67 Exp calls. The 2.15 GFLOP main
// work costs ~26 ms at one 4-lane instruction/cycle on eight 2.6 GHz cores.
// About 7 GiB of L1 traffic (4 GiB dot inputs, 2 GiB PV keys, weights,
// conversion and state) costs ~23 ms at 16 B/core/cycle. Even a quarter
// of each rate, serialized, gives ~196 ms before callback and dispatch.
// 32 KiB queries with a 2 KiB expanded key, or 32 KiB accumulators with
// a 1 KiB [32,8] panel, fit 64 KiB L1d. The BF16 KV tile fits L2. Each
// worker owns complete heads. Two parallel joins per chunk, no reduction
// across workers. The second pass reads the same selected positions.
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
constexpr int H = 16, D = 512, T = 32;
struct Pair { float32x4_t lo, hi; };

inline Pair unpack(const uint16_t* src) {
    auto x = vld1q_u16(src);
    auto zeros = vdupq_n_u16(0);
    return {vreinterpretq_f32_u16(vzip1q_u16(zeros, x)),
            vreinterpretq_f32_u16(vzip2q_u16(zeros, x))};
}

inline Pair add(Pair x, Pair y) {
    return {vaddq_f32(x.lo, y.lo), vaddq_f32(x.hi, y.hi)};
}

inline Pair mul(Pair x, float w) {
    return {vmulq_n_f32(x.lo, w), vmulq_n_f32(x.hi, w)};
}

inline float whole64(float32x4_t* s) {
    #pragma GCC unroll 8
    for (int i = 0; i < 8; ++i)
        s[i] = vpaddq_f32(s[2*i], s[2*i+1]);
    #pragma GCC unroll 4
    for (int i = 0; i < 4; ++i)
        s[i] = vpaddq_f32(s[2*i], s[2*i+1]);
    auto a = vpaddq_f32(s[0], s[1]);
    auto b = vpaddq_f32(s[2], s[3]);
    auto c = vpaddq_f32(a, b);
    auto d = vpadd_f32(vget_low_f32(c), vget_high_f32(c));
    return vpadds_f32(d);
}

inline float dot(const float* q, const float* k) {
    float32x4_t s[16];
    #pragma GCC unroll 16
    for (int i = 0; i < 16; ++i) {
        auto product = [=](int d) {
            return vmulq_f32(vld1q_f32(q+d), vld1q_f32(k+d));
        };
        auto halves = [&](int d) {
            return vaddq_f32(product(d), product(d+256));
        };
        int d = 4*i;
        auto lo = vaddq_f32(halves(d), halves(d+128));
        auto hi = vaddq_f32(halves(d+64), halves(d+192));
        s[i] = vaddq_f32(lo, hi);
    }
    return whole64(s) * (1.f / 16);
}

inline float denominator(const float* p, int n) {
    float padded[64] = {};
    std::memcpy(padded, p, n * sizeof(float));
    float32x4_t s[16];
    #pragma GCC unroll 16
    for (int i = 0; i < 16; ++i)
        s[i] = vld1q_f32(padded + i*4);
    return whole64(s);
}

// For 32 keys the first additions pair positions 16 apart. The root
// combines positions 0 and 1 after the 16, 8, 4, 2 splits.
template<int Step>
inline Pair full(const Pair* keys, const float* weights) {
    if constexpr (Step == T)
        return mul(keys[0], weights[0]);
    else
        return add(full<2*Step>(keys, weights),
                   full<2*Step>(keys+Step, weights+Step));
}

inline Pair tail(const Pair* keys, const float* weights, int n) {
    Pair tmp[T];
    for (int i = 0; i < n; ++i) tmp[i] = mul(keys[i], weights[i]);
    while (n > 1) {
        int split = (n+1)/2;
        for (int i = 0; i < n-split; ++i) tmp[i] = add(tmp[i], tmp[i+split]);
        n = split;
    }
    return tmp[0];
}
}  // namespace

// layout[row] holds the valid position count, then the packed offset
// of each tile. Alpha is the last lane of all but the first tile.
extern "C" void glm_attention_logits(const float* q, const uint16_t* kv,
                                     const int32_t* selected, const int32_t* layout,
                                     float* packed, int rows, int pitch,
                                     int stride, int threads) {
    int groups = rows < threads ? 8 : 1;
    #pragma omp parallel for schedule(static,1) num_threads(threads)
    for (int job = 0; job < rows*groups; ++job) {
        int r = job/groups, h0 = (job%groups)*(H/groups), h1 = h0+H/groups;
        const int32_t* meta = layout+r*stride;
        float peak[H] = {};
        for (int start = 0; start < meta[0]; start += T) {
            int n = std::min(T, meta[0]-start), width = n + (start != 0);
            float* tile = packed + meta[1+start/T];
            for (int i = 0; i < n; ++i) {
                const uint16_t* src = kv + selected[r*pitch+start+i]*D;
                alignas(64) float key[D];
                for (int j = 0; j < D; j += 8) {
                    auto x = unpack(src+j);
                    vst1q_f32(key+j, x.lo);
                    vst1q_f32(key+j+4, x.hi);
                }
                for (int h = h0; h < h1; ++h)
                    tile[h*width+i] = dot(q+(r*H+h)*D, key);
            }
            for (int h = h0; h < h1; ++h) {
                float* p = tile+h*width;
                if (start) p[n] = peak[h];
                float m = p[0];
                for (int i = 1; i < width; ++i) m = std::max(m, p[i]);
                peak[h] = m;
                for (int i = 0; i < width; ++i) p[i] -= m;
            }
        }
    }
}

extern "C" void glm_attention_reduce(const uint16_t* kv, const int32_t* selected,
                                     const int32_t* layout, const float* packed,
                                     float* denom, float* acc, int rows,
                                     int pitch, int stride, int threads) {
    int groups = rows < threads ? 8 : 1;
    #pragma omp parallel for schedule(static,1) num_threads(threads)
    for (int job = 0; job < rows*groups; ++job) {
        int r = job/groups, h0 = (job%groups)*(H/groups), h1 = h0+H/groups;
        const int32_t* meta = layout+r*stride;
        for (int start = 0; start < meta[0]; start += T) {
            int n = std::min(T, meta[0]-start), width = n + (start != 0);
            const float* tile = packed + meta[1+start/T];
            for (int h = h0; h < h1; ++h) {
                const float* p = tile+h*width;
                float s = denominator(p, n);
                float& prev = denom[r*H+h];
                prev = start ? std::fma(p[n], prev, s) : s;
            }
            const uint16_t* src[T];
            for (int i = 0; i < n; ++i)
                src[i] = kv + selected[r*pitch+start+i]*D;
            for (int d = 0; d < D; d += 8) {
                Pair keys[T];
                for (int i = 0; i < n; ++i) keys[i] = unpack(src[i]+d);
                for (int h = h0; h < h1; ++h) {
                    const float* p = tile+h*width;
                    Pair y = n == T ? full<1>(keys, p) : tail(keys, p, n);
                    float* dst = acc+(r*H+h)*D+d;
                    if (start) {
                        Pair prev = {vld1q_f32(dst), vld1q_f32(dst+4)};
                        y = add(mul(prev, p[n]), y);
                    }
                    vst1q_f32(dst, y.lo);
                    vst1q_f32(dst+4, y.hi);
                }
            }
        }
    }
}
