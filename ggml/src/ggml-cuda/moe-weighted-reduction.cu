#include "common-context.cuh"
#include "moe-weighted-reduction.cuh"
#include "convert.cuh"

#include "pascal/fusion/moe-wr-kd.cuh"

template <bool exact>
static bool kd_moe_wr_try(const float * experts, const float * expert_scale, const float * weights, float * dst,
        int64_t n_embd, int64_t n_tokens, int n_expert_used, cudaStream_t stream) {
    static const bool on = kd_env_on("GGML_CUDA_KD_MOEWR");
    if (!on || ggml_cuda_info().devices[ggml_cuda_get_device()].cc != GGML_CUDA_CC_DP4A ||
            n_tokens * n_expert_used * n_embd >= INT32_MAX || n_tokens > 65535) {
        return false;
    }
    if (n_tokens > 4 && (n_embd & 3) == 0 && (((uintptr_t) experts | (uintptr_t) dst) & 15) == 0) {
        const int n_embd4 = (int) (n_embd / 4);
        constexpr int threads = 256;
        const dim3 blocks(n_tokens, (n_embd4 + threads - 1) / threads, 1);
        switch (n_expert_used) {
            case 4: kd_moe_wr_f32_vec4<4, exact><<<blocks, threads, 0, stream>>>((const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4); return true;
            case 6: kd_moe_wr_f32_vec4<6, exact><<<blocks, threads, 0, stream>>>((const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4); return true;
            case 8: kd_moe_wr_f32_vec4<8, exact><<<blocks, threads, 0, stream>>>((const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4); return true;
            case 10: kd_moe_wr_f32_vec4<10, exact><<<blocks, threads, 0, stream>>>((const float4 *) experts, expert_scale, weights, (float4 *) dst, n_embd4); return true;
            default: return false;
        }
    }
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    switch (n_expert_used) {
        case 4: kd_moe_wr_f32<4, exact><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, (int) n_embd); return true;
        case 6: kd_moe_wr_f32<6, exact><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, (int) n_embd); return true;
        case 8: kd_moe_wr_f32<8, exact><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, (int) n_embd); return true;
        case 10: kd_moe_wr_f32<10, exact><<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, (int) n_embd); return true;
        default: return false;
    }
}

template <bool exact, typename T>
static void launch_moe_weighted_reduction(const T *     experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          T *           dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    if constexpr (std::is_same_v<T, float>) {
        if (kd_moe_wr_try<exact>(experts, expert_scale, weights, dst, n_embd, n_tokens, n_expert_used, stream)) {
            return;
        }
    }
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    moe_weighted_reduction<T, exact>
        <<<blocks, threads, 0, stream>>>(experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

template <bool exact>
static void moe_weighted_reduction_impl(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32 || experts->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == experts->type);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    const float * expert_scale_d = expert_scale ? (const float *) expert_scale->data : nullptr;
    if (experts->type == GGML_TYPE_BF16) {
        launch_moe_weighted_reduction<exact>((const nv_bfloat16 *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (nv_bfloat16 *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    } else {
        launch_moe_weighted_reduction<exact>((const float *) experts->data, expert_scale_d, (const float *) weights->data,
                                      (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DP4A) {
        moe_weighted_reduction_impl<true>(ctx, experts, expert_scale, weights, dst);
    } else {
        moe_weighted_reduction_impl<false>(ctx, experts, expert_scale, weights, dst);
    }
}
