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

