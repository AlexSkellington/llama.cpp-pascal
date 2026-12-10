#pragma once
// local patch kd-fuse (2026-12-05, Pascal sm_61 / P5000, Qwen4-35B-A3B decode): producers that also write the Q8_1
// activation of the MMVQ that consumes their output, plus the shared-expert tail in one kernel. Every fused kernel keeps
// the per-value float expressions of the kernels it replaces, so all outputs are bit-identical (checked with kd-bench).
#include "common.cuh"

// The per-value math of quantize_q8_1 (quantize.cu) for one value per lane, 32 lanes = one Q8_1 block (lane == iqs).
static __device__ __forceinline__ void kd_q8_1_one(const float xi, block_q8_1 * y, const int64_t ib, const int iqs) {
    float amax = fabsf(xi);
    amax = warp_reduce_max<QK8_1>(amax);

    const float  d = amax / 127.0f;
    const int8_t q = amax == 0.0f ? 0 : roundf(xi / d);

    const int sum = warp_reduce_sum<QK8_1, true>((int) q);

    y[ib].qs[iqs] = q;

    if (iqs > 0) {
        return;
    }

    y[ib].ds = make_half2(d, d * sum);
}

// The same math for 4 consecutive values per lane, 8 lanes (8k..8k+7 of a warp) = one Q8_1 block; i_first = flat index
// of v.x, a multiple of 4. max and the integer sum are exact, so the different lane grouping gives the same block.
static __device__ __forceinline__ void kd_q8_1_quad(const float4 v, block_q8_1 * y, const int64_t i_first) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = warp_reduce_max<8>(amax);

    const float  d  = amax / 127.0f;
    const int8_t q0 = amax == 0.0f ? 0 : roundf(v.x / d);
    const int8_t q1 = amax == 0.0f ? 0 : roundf(v.y / d);
    const int8_t q2 = amax == 0.0f ? 0 : roundf(v.z / d);
    const int8_t q3 = amax == 0.0f ? 0 : roundf(v.w / d);

    int sum = (int) q0 + (int) q1 + (int) q2 + (int) q3;
    sum = warp_reduce_sum<8>(sum);

    const int64_t ib  = i_first / QK8_1;
    const int     iqs = i_first % QK8_1;
    *(char4 *) &y[ib].qs[iqs] = make_char4(q0, q1, q2, q3);
    if (iqs == 0) {
        y[ib].ds = make_half2(d, d * sum);
    }
}

// keeps the compiler from contracting a separately rounded product into a following add (fma)
static __device__ __forceinline__ float kd_opaque(float v) {
    asm volatile("" : "+f"(v));
    return v;
}

static inline bool kd_env_on(const char * name) {
    const char * e = getenv(name);
    return !(e && atoi(e) == 0);
}

// unary.cu: scale (x*scale + bias) of a [ne0, nt] tensor, then silu of its first n_lo values per column, then the
// Q8_1 activation of the silu output ([padded, nt]); writes all three.
void kd_scale_silu_q8_1_cuda(const float * x, float * sc, float * si, void * q, int ne0, int n_lo, int64_t sx1, int64_t ssc1,
        int64_t ssi1, int padded, int nt, float scale, float bias, cudaStream_t stream);

// unary.cu: GGML_GLU_OP_SWIGLU (F32, as ggml_cuda_op_swiglu) plus the Q8_1 activation ([padded, rows]) of its output.
bool kd_swiglu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * glu, void * q, int64_t padded);

// norm.cu: RMS_NORM + MUL (as ggml_cuda_op_rms_norm_fused, vectorised path with 512 threads) plus the Q8_1 activation
// of the MUL output (flat layout, the consumer's ne10 must be a multiple of MATRIX_ROW_PADDING).
bool kd_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, void * q);

// norm.cu, local patch 0190: the gated hyper-connection combine (DSV4_HC_POST fused with its SIGMOID -> SCALE gate, as
// kd_hc_post_f32) computed inside kd_rms_norm_mul_q8_1_k for the RMS_NORM that reads it; writes the HC_POST output,
// the MUL output and the Q8_1 activation. Returns false (and launches nothing) when a precondition does not hold.
// unary.cu, local patch 0193: the linear-attention gate chain (alpha + dt -> softplus -> * a, optional sigmoid(beta)).
void lp0193_gdn_gate(ggml_backend_cuda_context & ctx, const float * alpha, const float * dt, const float * a, float * g_out,
        const float * beta, float * b_out, int H, int n, int sa1, int sb1);

// dsv4-hc.cu, local patch 0191: gated DSV4_HC_PRE (as kd_hc_pre_f32) plus the flat Q8_1 activation of its output.
bool lp0191_hc_pre_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q);

// fusion.cu, local patch 0191: the Q8_1 activation written by lp0191_hc_pre_q8, kept for the MMVQ consumers of the
// HC_PRE output in this graph evaluation. lp0191_cached_q8 returns it for a src1 that is exactly that output (same
// data, contiguous, same element count and row length), else nullptr. lp0191_check(g, i) drops it as soon as a node
// up to i writes memory overlapping the output; lp0191_reset drops it (start and end of every evaluation).
const void * lp0191_cached_q8(const ggml_tensor * src1);
void lp0191_check(const ggml_cgraph * g, int i);
void lp0191_reset();

bool lp0190_hc_post_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * hc, const ggml_tensor * post,
        float gate_in, float gate_out, ggml_tensor * rms_norm, ggml_tensor * mul, void * q);

// mmvf.cu: MUL_MAT (F32 [2048,1] weight, 1..4 columns, as kd_mmvf_k2048 with one row) -> sigmoid -> MUL (broadcast)
// -> ADD in one kernel; writes all four outputs.
bool kd_shexp_tail(ggml_backend_cuda_context & ctx, ggml_tensor * mm, ggml_tensor * sig, ggml_tensor * mul, ggml_tensor * add);
