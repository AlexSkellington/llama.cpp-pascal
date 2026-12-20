// packed warp sum (GGML_CUDA_NO_PACKED_REDUCE turns it off).
// Alex_C.T Pascal fork, D5 category "mmvq". Fragment of ggml/src/ggml-cuda/common.cuh: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/mmvq.md.
// Packed warp sum (GGML_CUDA_NO_PACKED_REDUCE turns it off): reduces n floats with about n + log2(width/n) shuffles instead of
// n*log2(width); each value meets the same partners in the same order as warp_reduce_sum, so every sum is bit-identical.
static constexpr __host__ __device__ int warp_reduce_packed_slots(int n) {
    return n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : n <= 8 ? 8 : n <= 16 ? 16 : n <= 32 ? 32 : 64;
}

template<int width, int offset, int cnt, int P>
static __device__ __forceinline__ void warp_reduce_sum_packed_step(float (&p)[P], const int lane) {
    if constexpr (offset > 0) {
        if constexpr (cnt > 1) {
            // lanes with this offset bit set keep the upper half of the values and send the lower half to their partner
            const bool upper = (lane & offset) != 0;
#pragma unroll
            for (int k = 0; k < cnt/2; ++k) {
                const float keep = upper ? p[k + cnt/2] : p[k];
                const float send = upper ? p[k] : p[k + cnt/2];
                p[k] = keep + ggml_cuda_shfl_xor(send, offset, width);
            }
            warp_reduce_sum_packed_step<width, offset/2, cnt/2, P>(p, lane);
        } else {
            p[0] += ggml_cuda_shfl_xor(p[0], offset, width);
            warp_reduce_sum_packed_step<width, offset/2, 1, P>(p, lane);
        }
    }
}

// Returns the full sum of v[lane / (width/P)], P = warp_reduce_packed_slots(n); lanes past the last value get a sum of zeros.
template<int width, int n>
static __device__ __forceinline__ float warp_reduce_sum_packed(const float (&v)[n]) {
    constexpr int P = warp_reduce_packed_slots(n);
    static_assert(n >= 1 && P <= width && (width & (width - 1)) == 0, "packed warp sum needs n <= width");
    const int lane = threadIdx.x % width;
#if defined(GGML_USE_HIP)
    float r = 0.0f;
#pragma unroll
    for (int k = 0; k < n; ++k) {
        const float s = warp_reduce_sum_impl<float, width>(v[k]);
        r = lane / (width/P) == k ? s : r;
    }
    return r;
#else
    float p[P];
#pragma unroll
    for (int k = 0; k < P; ++k) {
        p[k] = k < n ? v[k] : 0.0f;
    }
    warp_reduce_sum_packed_step<width, width/2, P, P>(p, lane);
    return p[0];
#endif // defined(GGML_USE_HIP)
}

