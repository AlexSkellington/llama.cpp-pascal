// Expert selection on sm_61 with the results of the single kernels: SOFT_MAX | SIGMOID | SQRT(SOFTPLUS) [-> ADD(bias)] [-> group mask]
// -> ARGSORT -> GET_ROWS [-> SUM_ROWS -> CLAMP | SCALE -> DIV | -> SOFT_MAX] [-> SCALE], up to 32 used experts.
// Alex_C.T Pascal fork, category "fusion". Fragment of ggml-cuda/topk-moe.cu, not a standalone header; docs/backend/pascal/fusion.md.

static constexpr int TOPK_SHORT_NCOLS = 8;

// the sum of one value per lane as reduce_rows_f32_short and soft_max_f32_short add up to 8 values: one by one
static __device__ __forceinline__ float topk_sum_short(const float v, const int n) {
    float sum = __shfl_sync(0xffffffff, v, 0);
#pragma unroll 1
    for (int k = 1; k < n; k++) {
        sum = __fadd_rn(sum, __shfl_sync(0xffffffff, v, k));
    }
    return sum;
}

// plain: softmax scores without bias, groups or a softmax over the used experts. It is a kernel of its own because short code matters
// here: each launch while decoding fetches its code again (0025).
template <int n_experts, bool plain>
__launch_bounds__(TOPK_MOE_ROWS_PER_BLOCK * WARP_SIZE, 1)
static __global__ void Alex_C_T_topk_moe(const float * logits, float * weights, int32_t * ids, const float * bias, const int n_rows,
        const int n_used, const float clamp_val, const float scale_val, const topk_moe_config config) {
    constexpr int n = n_experts < WARP_SIZE ? 1 : n_experts / WARP_SIZE;
    const int row  = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= n_rows) {
        return;
    }
    logits  += (int64_t) n_experts * row;
    weights += (int64_t) n_used * row;
    ids     += (int64_t) n_experts * row;

    float wt[n];
#pragma unroll
    for (int i = 0; i < n; i++) {
        wt[i] = n_experts >= WARP_SIZE || lane < n_experts ? logits[i * WARP_SIZE + lane] : -INFINITY;
    }
    __syncthreads(); // weights and ids can alias logits

    if (plain || !(config.use_sigmoid || config.use_sqrt_softplus || config.delayed_softmax)) {
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < n; i++) {
            mx = max(mx, wt[i]);
        }
        mx = warp_reduce_max<WARP_SIZE>(mx);

        // soft_max_f32 has one value per thread: it adds each group of 32 values first, then the groups
        float group = 0.0f;
        float sum   = 0.0f;
#pragma unroll
        for (int i = 0; i < n; i++) {
            const float val = expf(wt[i] - mx);
            wt[i] = val;
            sum   = n_experts <= TOPK_SHORT_NCOLS ? topk_sum_short(val, n_experts) :
                warp_reduce_sum<WARP_SIZE>(n_experts >= WARP_SIZE || lane < n_experts ? val : 0.0f);
            if (lane == i) {
                group = sum;
            }
        }
        const float inv_sum = 1.0f / (n > 1 ? warp_reduce_sum<WARP_SIZE>(group) : sum);
#pragma unroll
        for (int i = 0; i < n; i++) {
            wt[i] *= inv_sum;
        }
    } else if (config.use_sigmoid) {
        sigmoid_warp_inplace<n, false>(wt, n_experts, lane);
    } else if (config.use_sqrt_softplus) {
        sqrt_softplus_warp_inplace<n, false>(wt, n_experts, lane);
    }

    // sel picks the experts, wt holds their weights. NaN: see topk_moe_cuda
    float sel[n];
#pragma unroll
    for (int i = 0; i < n; i++) {
        const bool used = n_experts >= WARP_SIZE || lane < n_experts;
        if (__isnanf(wt[i])) {
            wt[i] = -FLT_MAX;
        }
        sel[i] = !used ? -INFINITY : plain || bias == nullptr ? wt[i] : wt[i] + bias[i * WARP_SIZE + lane];
        if (!plain && __isnanf(sel[i])) {
            sel[i] = -FLT_MAX;
        }
    }
    if (!plain && config.n_groups > 0) {
        group_mask_warp_inplace<n_experts>(sel, config.n_groups, config.n_group_used, lane);
    }

    float out = 0.0f; // lane k holds the weight of the k-th used expert
#pragma unroll 1
    for (int k = 0; k < n_used; k++) {
        float best = sel[0];
#pragma unroll
        for (int i = 1; i < n; i++) {
            best = fmaxf(best, sel[i]);
        }
        best = warp_reduce_max<WARP_SIZE>(best);

        int e = n_experts; // lowest expert with the best value
#pragma unroll
        for (int i = n - 1; i >= 0; i--) {
            if (sel[i] == best && (n_experts >= WARP_SIZE || lane < n_experts)) {
                e = i * WARP_SIZE + lane;
            }
        }
#pragma unroll 1
        for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
            e = min(e, __shfl_xor_sync(0xffffffff, e, o));
        }
        float w = 0.0f;
#pragma unroll
        for (int i = 0; i < n; i++) {
            if (e == i * WARP_SIZE + lane) {
                w      = wt[i];
                sel[i] = -INFINITY;
            }
        }
        if (!plain) {
            best = __shfl_sync(0xffffffff, w, e & (WARP_SIZE - 1));
        }
        if (k == lane) {
            out    = best;
            ids[k] = e;
        }
    }

    // SUM_ROWS adds the used weights by their place in the order, not by expert
    if (config.with_norm) {
        const float sum = n_used <= TOPK_SHORT_NCOLS ? topk_sum_short(out, n_used) : warp_reduce_sum<WARP_SIZE>(out);
        out /= max(sum, clamp_val) + config.norm_bias;
    }
    if (!plain && config.delayed_softmax) {
        const float mx  = warp_reduce_max<WARP_SIZE>(lane < n_used ? out : -INFINITY);
        const float val = lane < n_used ? expf(out - mx) : 0.0f;
        const float sum = n_used <= TOPK_SHORT_NCOLS ? topk_sum_short(val, n_used) : warp_reduce_sum<WARP_SIZE>(val);
        out = val * (1.0f / sum);
    }
    if (lane < n_used) {
        weights[lane] = out * scale_val;
    }
}

template <int... Ns>
static bool Alex_C_T_topk_moe_launch(const float * logits, float * weights, int32_t * ids, const float * bias, const int n_rows,
        const int n_experts, const int n_used, const float clamp_val, const float scale_val, const topk_moe_config config, cudaStream_t stream) {
    const bool plain = bias == nullptr && !config.use_sigmoid && !config.use_sqrt_softplus && !config.delayed_softmax && config.n_groups == 0;
    const dim3 blocks((n_rows + TOPK_MOE_ROWS_PER_BLOCK - 1) / TOPK_MOE_ROWS_PER_BLOCK, 1, 1);
    const dim3 threads(WARP_SIZE, TOPK_MOE_ROWS_PER_BLOCK, 1);

    const auto launch = [&](auto tag) {
        constexpr int N = decltype(tag)::value;
        if (N != n_experts) {
            return false;
        }
        const auto kernel = plain ? Alex_C_T_topk_moe<N, true> : Alex_C_T_topk_moe<N, false>;
        kernel<<<blocks, threads, 0, stream>>>(logits, weights, ids, bias, n_rows, n_used, clamp_val, scale_val, config);
        CUDA_CHECK(cudaGetLastError());
        return true;
    };
    return (launch(std::integral_constant<int, Ns>{}) || ...);
}
