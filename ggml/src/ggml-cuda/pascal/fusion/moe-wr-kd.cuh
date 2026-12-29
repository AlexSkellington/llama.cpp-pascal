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

