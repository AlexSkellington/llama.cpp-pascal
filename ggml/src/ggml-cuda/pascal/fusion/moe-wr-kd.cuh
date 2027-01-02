#pragma once

// Keep intermediate MUL and ADD rounding identical to separate GGML nodes.
template <typename T>
static __device__ __forceinline__ float moe_reduction_round(float value) {
    return ggml_cuda_cast<float>(ggml_cuda_cast<T>(value));
}

template <typename T>
static __device__ __forceinline__ float moe_reduction_product(T expert, const float * scale, float weight, uint64_t row) {
    float value = ggml_cuda_cast<float>(expert);
    if (scale != nullptr) {
        value = moe_reduction_round<T>(__fmul_rn(value, scale[row]));
    }
    return moe_reduction_round<T>(__fmul_rn(value, weight));
}

// T: type of the experts and of dst (float or nv_bfloat16), the sum is F32
template <typename T, bool exact>
static __global__ void moe_weighted_reduction(const T *     __restrict__ experts,
                                              const float * __restrict__ expert_scale,
                                              const float * __restrict__ weights,
                                              T *           __restrict__ dst,
                                              const int64_t n_embd,
                                              const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row = (uint64_t) token * n_expert_used;
    float sum;
    if constexpr (exact) {
        sum = moe_reduction_product(experts[first_row * n_embd + col], expert_scale, weights[first_row], first_row);
    } else {
        const float first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        sum = (ggml_cuda_cast<float>(experts[first_row * n_embd + col]) * first_scale) * weights[first_row];
    }

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row = first_row + expert;
        if constexpr (exact) {
            const float product = moe_reduction_product(experts[row * n_embd + col], expert_scale, weights[row], row);
            sum = moe_reduction_round<T>(__fadd_rn(sum, product));
        } else {
            const float scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += (ggml_cuda_cast<float>(experts[row * n_embd + col]) * scale) * weights[row];
        }
    }
    dst[token * n_embd + col] = ggml_cuda_cast<T>(sum);
}

template <int NU, bool exact>
static __global__ void kd_moe_wr_f32(const float * __restrict__ experts, const float * __restrict__ expert_scale,
        const float * __restrict__ weights, float * __restrict__ dst, const int n_embd) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row = (uint64_t) token * NU;
    float sum;
    if constexpr (exact) {
        sum = moe_reduction_product(experts[first_row * n_embd + col], expert_scale, weights[first_row], first_row);
    } else {
        const float first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
        sum = ((experts[first_row * n_embd + col]) * first_scale) * weights[first_row];
    }

#pragma unroll
    for (int expert = 1; expert < NU; ++expert) {
        const uint64_t row = first_row + expert;
        if constexpr (exact) {
            const float product = moe_reduction_product(experts[row * n_embd + col], expert_scale, weights[row], row);
            sum = __fadd_rn(sum, product);
        } else {
            const float scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
            sum += ((experts[row * n_embd + col]) * scale) * weights[row];
        }
    }
    dst[token * n_embd + col] = sum;
}

template <int NU, bool exact>
static __global__ void kd_moe_wr_f32_vec4(const float4 * __restrict__ experts4, const float * __restrict__ expert_scale,
        const float * __restrict__ weights, float4 * __restrict__ dst4, const int n_embd4) {
    __shared__ float s_w[NU];
    __shared__ float s_s[NU];
    const int64_t token = blockIdx.x;
    const uint64_t first_row = (uint64_t) token * NU;
    if (threadIdx.x < NU) {
        s_w[threadIdx.x] = weights[first_row + threadIdx.x];
        s_s[threadIdx.x] = expert_scale != nullptr ? expert_scale[first_row + threadIdx.x] : 1.0f;
    }
    __syncthreads();

    const int64_t col4 = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col4 >= n_embd4) {
        return;
    }

    const bool has_scale = expert_scale != nullptr;
    const float4 * eb = experts4 + first_row * n_embd4 + col4;
    const float4 e0 = eb[0];
    const float w0 = s_w[0];
    const float sc0 = s_s[0];
    float sx, sy, sz, sw;
    if constexpr (exact) {
        sx = __fmul_rn(has_scale ? __fmul_rn(e0.x, sc0) : e0.x, w0);
        sy = __fmul_rn(has_scale ? __fmul_rn(e0.y, sc0) : e0.y, w0);
        sz = __fmul_rn(has_scale ? __fmul_rn(e0.z, sc0) : e0.z, w0);
        sw = __fmul_rn(has_scale ? __fmul_rn(e0.w, sc0) : e0.w, w0);
    } else {
        sx = (e0.x * sc0) * w0;
        sy = (e0.y * sc0) * w0;
        sz = (e0.z * sc0) * w0;
        sw = (e0.w * sc0) * w0;
    }

#pragma unroll
    for (int expert = 1; expert < NU; ++expert) {
        const float4 e = eb[(uint64_t) expert * n_embd4];
        const float w = s_w[expert];
        const float sc = s_s[expert];
        if constexpr (exact) {
            sx = __fadd_rn(sx, __fmul_rn(has_scale ? __fmul_rn(e.x, sc) : e.x, w));
            sy = __fadd_rn(sy, __fmul_rn(has_scale ? __fmul_rn(e.y, sc) : e.y, w));
            sz = __fadd_rn(sz, __fmul_rn(has_scale ? __fmul_rn(e.z, sc) : e.z, w));
            sw = __fadd_rn(sw, __fmul_rn(has_scale ? __fmul_rn(e.w, sc) : e.w, w));
        } else {
            sx += (e.x * sc) * w;
            sy += (e.y * sc) * w;
            sz += (e.z * sc) * w;
            sw += (e.w * sc) * w;
        }
    }
    dst4[token * n_embd4 + col4] = make_float4(sx, sy, sz, sw);
}

