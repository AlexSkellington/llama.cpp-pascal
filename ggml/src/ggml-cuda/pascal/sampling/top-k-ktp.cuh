// kt-prefill: top_k_radix_select with a parallel bin search.
// Alex_C.T Pascal fork, D5 category "sampling". Fragment of ggml/src/ggml-cuda/top-k.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/sampling.md.
// local patch kt-prefill r3 (sm_61, GGML_CUDA_KTP_TOPK=0 disables): top_k_radix_select with the bin search done by all
// threads. Thread b holds S(b) = sum of the bins >= b (integer suffix scan). The serial loop stops at the highest bin b
// with S(b) >= rank (bin 0 if none above 0) and leaves rank - S(b+1): exactly one thread meets that condition and
// writes the same state. Integer arithmetic only, so the selection (and the ties order) is unchanged.
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void ktp_top_k_radix_select(
        const int * __restrict__ block_histograms,
        top_k_radix_state * __restrict__ states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(NBINS == BLOCK_SIZE, "one bin per thread");

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;
    __shared__ int warp_sum[nwarps];

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms[offset + tid];
    }

    int s = count; // inclusive suffix sum inside the warp
#pragma unroll
    for (int o = 1; o < warp_size; o <<= 1) {
        const int t = __shfl_down_sync(0xFFFFFFFF, s, o, warp_size);
        if (lane + o < warp_size) {
            s += t;
        }
    }
    if (lane == 0) {
        warp_sum[warp] = s;
    }
    const top_k_radix_state state0 = states[row];
    __syncthreads();
    for (int w = warp + 1; w < nwarps; ++w) {
        s += warp_sum[w];
    }
    const int s_above = s - count; // S(b + 1)
    const int rank    = state0.rank;
    const bool sel = tid == 0 ? s_above < rank : (s >= rank && s_above < rank);
    if (sel) {
        top_k_radix_state state = state0;
        state.rank        = rank - s_above;
        state.prefix      |= (uint32_t) tid << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states[row] = state;
    }
}

// Single-block fused 4-pass radix select + gather for one row per block on sm_61.
// Replaces 10 sequential kernel launches + global histogram pool allocations when the row fits cleanly in L2.
// Produces the exact same threshold, >threshold set, and lowest-column-first tie order as top_k_radix_cuda.
template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void ktp_top_k_radix_fused(
        const float * __restrict__ src,
        int * __restrict__ dst,
        int ncols,
        int k) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    static_assert(NBINS == BLOCK_SIZE, "one bin per thread");

    const int row  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid % warp_size;
    const int warp = tid / warp_size;

    const float * row_src = src + (size_t) row * ncols;
    int *         row_dst = dst + (size_t) row * k;

    __shared__ int      histogram[NBINS];
    __shared__ int      warp_sum[nwarps];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_prefix_mask;
    __shared__ int      s_rank;
    __shared__ int      s_greater_count;

    if (tid == 0) {
        s_prefix        = 0;
        s_prefix_mask   = 0;
        s_rank          = k;
        s_greater_count = 0;
    }
    __syncthreads();

    for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
        histogram[tid] = 0;
        __syncthreads();

        const uint32_t prefix      = s_prefix;
        const uint32_t prefix_mask = s_prefix_mask;
        const int      rank        = s_rank;
        for (int col = tid; col < ncols; col += BLOCK_SIZE) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
            }
        }
        __syncthreads();

        const int count = histogram[tid];
        int s = count; // inclusive suffix sum inside the warp
#pragma unroll
        for (int o = 1; o < warp_size; o <<= 1) {
            const int t = __shfl_down_sync(0xFFFFFFFF, s, o, warp_size);
            if (lane + o < warp_size) {
                s += t;
            }
        }
        if (lane == 0) {
            warp_sum[warp] = s;
        }
        __syncthreads();
        for (int w = warp + 1; w < nwarps; ++w) {
            s += warp_sum[w];
        }
        const int s_above = s - count;
        const bool sel = tid == 0 ? s_above < rank : (s >= rank && s_above < rank);
        if (sel) {
            s_rank        = rank - s_above;
            s_prefix      = prefix      | ((uint32_t) tid << shift);
            s_prefix_mask = prefix_mask | ((uint32_t) (NBINS - 1) << shift);
        }
        __syncthreads();
    }

    const uint32_t threshold = s_prefix;
    const int      rank      = s_rank;
    int            tie_written = 0;

    for (int base = 0; base < ncols; base += BLOCK_SIZE) {
        const int col = base + tid;
        bool is_gt  = false;
        bool is_tie = false;
        if (col < ncols) {
            const uint32_t key = top_k_float_to_ordered(row_src[col]);
            is_gt  = key > threshold;
            is_tie = key == threshold;
        }

        const ggml_cuda_thread_mask_t gt_mask = ggml_cuda_ballot(is_gt);
        int gt_base = 0;
        if (lane == 0 && gt_mask != 0) {
            gt_base = atomicAdd(&s_greater_count, ggml_cuda_popc(gt_mask));
        }
        gt_base = __shfl_sync(0xFFFFFFFF, gt_base, 0);
        if (is_gt) {
            const int pos = gt_base + ggml_cuda_popc(gt_mask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
            row_dst[pos] = col;
        }

        if (tie_written < rank) {
            const ggml_cuda_thread_mask_t tie_mask = ggml_cuda_ballot(is_tie);
            if (lane == 0) {
                warp_sum[warp] = ggml_cuda_popc(tie_mask);
            }
            __syncthreads();
            int before     = 0;
            int total_ties = 0;
#pragma unroll
            for (int w = 0; w < nwarps; ++w) {
                before     += w < warp ? warp_sum[w] : 0;
                total_ties += warp_sum[w];
            }
            if (is_tie) {
                const int tie_pos = tie_written + before + ggml_cuda_popc(tie_mask & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
                if (tie_pos < rank) {
                    row_dst[k - rank + tie_pos] = col;
                }
            }
            tie_written += total_ties;
            __syncthreads();
        }
    }
}

