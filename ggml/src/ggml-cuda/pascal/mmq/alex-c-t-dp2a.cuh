// Alex_C_T DP2A prefill matmul (Alex_C.T Pascal fork, D5 category "mmq"). Opt-in: GGML_CUDA_DP2A_PREFILL=1.
// Weights int8 (Q8_0), activations int16: one float scale per 32 values (block_q16_alex_c_t). Design and status:
// docs/backend/pascal/dp2a-prefill.md.
#pragma once

#include "../common-all.cuh"

#define QK16_ALEX_C_T 32
typedef struct {
    float   d;                       // scale: x ~= d * qs
    int16_t qs[QK16_ALEX_C_T];       // round(x / d), |qs| <= 32767
} block_q16_alex_c_t;
static_assert(sizeof(block_q16_alex_c_t) == 4 + 2*QK16_ALEX_C_T, "wrong block_q16_alex_c_t size");

// true when the switch is on and the DP2A kernel takes this MUL_MAT (Q8_0 weights, F32 activations, a prefill batch);
// false leaves the matmul to the usual path untouched
bool ggml_cuda_alex_c_t_dp2a_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst);
