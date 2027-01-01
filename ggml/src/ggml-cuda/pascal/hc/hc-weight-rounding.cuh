#pragma once

template <bool exact>
static __device__ __forceinline__ float dsv4_hc_weight(
        float x, float scale_in, float base, float scale_out, float bias_out) {
    if constexpr (exact) {
        // MUL and ADD are separate nodes. The final affine transform is one SCALE node.
        const float v = __fadd_rn(__fmul_rn(x, scale_in), base);
        const float gate = 1.0f / (1.0f + expf(-v));
        return __fmaf_rn(scale_out, gate, bias_out);
    } else {
        const float v = x * scale_in + base;
        return scale_out / (1.0f + expf(-v)) + bias_out;
    }
}
