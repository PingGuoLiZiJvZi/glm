#include <arm_neon.h>
#include <cstdint>
#include <cstring>

// Compare every bit and check both signs of infinity and every NaN payload.
// The maximum unsigned magnitude of the FP bit patterns is finite iff all are.
extern "C" bool glm_finite_equal(const uint8_t* left, const uint8_t* right,
                                 size_t bytes, unsigned width) {
    if ((width != 4 && width != 2) || bytes % width) return false;
    auto diff = vdupq_n_u8(0);
    auto top32 = vdupq_n_u32(0);
    auto top16 = vdupq_n_u16(0);
    size_t i = 0;
    for (; i+16 <= bytes; i+=16) {
        auto a = vld1q_u8(left+i);
        diff = vorrq_u8(diff, veorq_u8(a, vld1q_u8(right+i)));
        if (width == 4)
            top32 = vmaxq_u32(top32, vandq_u32(vreinterpretq_u32_u8(a), vdupq_n_u32(0x7fffffffu)));
        else
            top16 = vmaxq_u16(top16, vandq_u16(vreinterpretq_u16_u8(a), vdupq_n_u16(0x7fffu)));
    }
    if (vmaxvq_u8(diff) || vmaxvq_u32(top32) >= 0x7f800000u || vmaxvq_u16(top16) >= 0x7f80u)
        return false;
    for (; i < bytes; i+=width) {
        uint32_t raw = 0;
        std::memcpy(&raw, left+i, width);
        if (std::memcmp(left+i, right+i, width)) return false;
        if (width == 4 ? (raw & 0x7fffffffu) >= 0x7f800000u : (raw & 0x7fffu) >= 0x7f80u)
            return false;
    }
    return true;
}
