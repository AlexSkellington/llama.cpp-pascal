#pragma once
// Alex_C.T: conversions for sm_61 with FP32 and INT32 only, where the usual ones compute in FP64 or F16. Same bits for every input,
// checked by tests/pascal/diag/convert-exact.cu.

// FP32 to FP8 E4M3, as __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3): ties go to the even result, everything above 448 and
// infinity become 448, every NaN becomes 0x7F
static __host__ __device__ __forceinline__ uint8_t Alex_C_T_fp32_to_f8_e4m3(const float x) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    const uint32_t sign = (bits >> 24) & 0x80u;
    const uint32_t mag  = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) {
        return 0x7F;
    }
    if (mag < 0x3C800000u) {
        // below 2^-6 the result counts steps of 2^-9, the last bit of a float at 2^14
        const float s = 16384.0f + fabsf(x);
        uint32_t steps;
        memcpy(&steps, &s, sizeof(steps));
        return (uint8_t) (sign | (steps & 0xFu));
    }
    // 448 is the largest value; keep 3 of 23 mantissa bits, a tie goes to the even result, then move the exponent bias from 127 to 7
    const uint32_t m = mag < 0x43E00000u ? mag : 0x43E00000u;
    return (uint8_t) (sign | (((m + 0x7FFFFu + ((m >> 20) & 1u)) >> 20) - (120u << 3)));
}

#if defined(__CUDACC__)
// Q8_0 value times F16 scale as __hmul: FP32 holds the product (8 x 11 bits) exactly, so there is one rounding
static __device__ __forceinline__ half Alex_C_T_mul_i8_f16(const int8_t q, const half scale) {
    return __float2half_rn(q*__half2float(scale));
}
#endif // defined(__CUDACC__)
