// TQ1_0 and TQ2_0 (ternary weights, values -d, 0, +d) on CUDA. Alex_C.T Pascal fork. Opt-in: GGML_CUDA_TQ=1.
// Device functions and launchers for get_rows, dequantize and MMVQ; included by getrows.cu, convert.cu and mmvq.cu.
// The layouts follow dequantize_row_tq1_0 / dequantize_row_tq2_0 in ggml-quants.c:
// - TQ2_0: element 128*h + 32*l + m (h < 2, l < 4, m < 32) is bits 2l..2l+1 of qs[32*h + m], value q - 1;
// - TQ1_0: 5 base-3 digits per qs byte, 4 per qh byte, read as ((uint8_t)(byte * 3^n) * 3) >> 8, value t - 1:
//   elements 0..159 are digit n = e/32 of qs[e%32], 160..239 digit n = (e-160)/16 of qs[32 + (e-160)%16],
//   240..255 digit n = (e-240)/4 of qh[(e-240)%4].
#pragma once

#include "../../common.cuh"
#include "../../convert.cuh"
#include "../../vecdotq.cuh"

#include <cstdlib>

static bool ggml_cuda_tq_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_TQ");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

static __device__ __forceinline__ int alex_c_t_tq1_trit(const uint8_t byte, const int n) {
    constexpr uint8_t pow3[5] = {1, 3, 9, 27, 81};
    const uint8_t q = (uint8_t) (byte * pow3[n]);
    return ((uint16_t) q * 3) >> 8;   // 0, 1 or 2
}

// digit (0..2) of element e (0..255) of a TQ1_0 block
static __device__ __forceinline__ int alex_c_t_tq1_digit(const block_tq1_0 * x, const int e) {
    if (e < 160) {
        return alex_c_t_tq1_trit(x->qs[e % 32], e / 32);
    }
    if (e < 240) {
        return alex_c_t_tq1_trit(x->qs[32 + (e - 160) % 16], (e - 160) / 16);
    }
    return alex_c_t_tq1_trit(x->qh[(e - 240) % 4], (e - 240) / 4);
}

// dequantize_kq_t: 32 threads, thread tid writes elements 8*tid .. 8*tid+7 of super-block ibs
template<typename dst_t>
static __device__ __forceinline__ void dequantize_tq1_0(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_tq1_0 * x = (const block_tq1_0 *) vx + ibs;
    const float d = __half2float(x->d);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int e = 8*tid + k;
        yy[e] = ggml_cuda_cast<dst_t>((float) (alex_c_t_tq1_digit(x, e) - 1) * d);
    }
}

template<typename dst_t>
static __device__ __forceinline__ void dequantize_tq2_0(const void * vx, const int64_t ibs, dst_t * yy, const int tid) {
    const block_tq2_0 * x = (const block_tq2_0 *) vx + ibs;
    const float d = __half2float(x->d);
    const int e0 = 8*tid;
    const int h  = e0 / 128;
    const int l  = (e0 % 128) / 32;
    const int m0 = e0 % 32;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = (x->qs[32*h + m0 + k] >> (2*l)) & 3;
        yy[e0 + k] = ggml_cuda_cast<dst_t>((float) (q - 1) * d);
    }
}

template<typename dst_t, int type>
static __global__ void alex_c_t_dequantize_block_tq(const void * __restrict__ vx, dst_t * __restrict__ yy) {
    const int64_t i = blockIdx.x;
    if constexpr (type == GGML_TYPE_TQ1_0) {
        dequantize_tq1_0(vx, i, yy + i*QK_K, threadIdx.x);
    } else {
        dequantize_tq2_0(vx, i, yy + i*QK_K, threadIdx.x);
    }
}

template<typename dst_t>
static void dequantize_row_tq1_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    alex_c_t_dequantize_block_tq<dst_t, GGML_TYPE_TQ1_0><<<k / QK_K, 32, 0, stream>>>(vx, y);
}

template<typename dst_t>
static void dequantize_row_tq2_0_cuda(const void * vx, dst_t * y, const int64_t k, cudaStream_t stream) {
    alex_c_t_dequantize_block_tq<dst_t, GGML_TYPE_TQ2_0><<<k / QK_K, 32, 0, stream>>>(vx, y);
}

// MMVQ: one call per q8_1 block, iqs = 0..7 picks the block of 32 values inside the 256-value super-block
#define VDR_TQ1_0_Q8_1_MMVQ 1
#define VDR_TQ2_0_Q8_1_MMVQ 1

// sum over 4 bytes of (q - 1) * u = dp4a(q, u) - dp4a(1, u)
static __device__ __forceinline__ int alex_c_t_tq_dot4(const int q, const int u, const int sumi) {
    return ggml_cuda_dp4a(q, u, ggml_cuda_dp4a(-1 /* all four bytes -1 */, u, sumi));
}

static __device__ __forceinline__ float vec_dot_tq2_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_tq2_0 * x = (const block_tq2_0 *) vbq + kbx;
    const int h = iqs / 4;
    const int l = iqs % 4;

    int sumi = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = (get_int_b2(x->qs, 8*h + k) >> (2*l)) & 0x03030303;
        sumi = alex_c_t_tq_dot4(q, get_int_b4(bq8_1[iqs].qs, k), sumi);
    }
    return __half2float(x->d) * __low2float(bq8_1[iqs].ds) * sumi;
}

static __device__ __forceinline__ float vec_dot_tq1_0_q8_1(
    const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs) {

    const block_tq1_0 * x = (const block_tq1_0 *) vbq + kbx;

    int sumi = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int e0 = 32*iqs + 4*k;   // 4 consecutive elements, all from the same digit group
        int q = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            q |= alex_c_t_tq1_digit(x, e0 + b) << (8*b);
        }
        sumi = alex_c_t_tq_dot4(q, get_int_b4(bq8_1[iqs].qs, k), sumi);
    }
    return __half2float(x->d) * __low2float(bq8_1[iqs].ds) * sumi;
}
