#include "moe-weighted-reduction.cuh"

static __global__ void moe_weighted_reduction_f32(const float * __restrict__ experts,
                                                  const float * __restrict__ expert_scale,
                                                  const float * __restrict__ weights,
                                                  float * __restrict__ dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

// local patch kd-moewr (sm_61): the same per-column sum for a compile-time expert count -- all expert loads issued
// the original loop body verbatim, fully unrolled for a compile-time expert count (all loads in flight).
// GGML_CUDA_KD_MOEWR=0 disables.
template <int NU>
static __global__ void kd_moe_wr_f32(const float * __restrict__ experts, const float * __restrict__ expert_scale,
        const float * __restrict__ weights, float * __restrict__ dst, const int n_embd) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    const uint64_t first_row   = (uint64_t) token * NU;
    const float    first_scale = expert_scale != nullptr ? expert_scale[first_row] : 1.0f;
    float          sum         = (experts[first_row * n_embd + col] * first_scale) * weights[first_row];

#pragma unroll
    for (int expert = 1; expert < NU; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale != nullptr ? expert_scale[row] : 1.0f;
        sum += (experts[row * n_embd + col] * scale) * weights[row];
    }
    dst[token * n_embd + col] = sum;
}

static bool kd_moe_wr_try(const float * experts, const float * expert_scale, const float * weights, float * dst,
        int64_t n_embd, int64_t n_tokens, int n_expert_used, cudaStream_t stream) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_KD_MOEWR"); return !(e && atoi(e) == 0); }();
    if (!on || ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_DP4A ||
            n_tokens * n_expert_used * n_embd >= INT32_MAX || n_tokens > 65535) {
        return false;
    }
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    switch (n_expert_used) {
        case 4: kd_moe_wr_f32<4><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, (int) n_embd); return true;
        case 6: kd_moe_wr_f32<6><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, (int) n_embd); return true;
        case 8: kd_moe_wr_f32<8><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, (int) n_embd); return true;
        case 10: kd_moe_wr_f32<10><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, (int) n_embd); return true;
        default: return false;
    }
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    if (kd_moe_wr_try(experts, expert_scale, weights, dst, n_embd, n_tokens, n_expert_used, stream)) {
        return;
    }
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction_f32
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
