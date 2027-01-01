// Alex_C.T: the small FP32 all-reduce (0029) with a grid that follows the size and the SM count, alex-c-t-ar-grid.h. Included by p2p-allreduce.cu.
//
// The sums are those of lp0029_allreduce_f32, a + b per value, whatever block adds them.
// The grid differs from call to call, so every call advances all counters: with one count per block, two blocks could pick different
// halves of the receive buffer for the same values and a card that is one call ahead would overwrite what its peer still has to add.

static __device__ __forceinline__ void Alex_C_T_ar_add(float & a, const float b) {
    a += b;
}

static __device__ __forceinline__ void Alex_C_T_ar_add(float4 & a, const float4 b) {
    a = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <typename T> // float4 or float
static __global__ void Alex_C_T_allreduce_f32(
        T * __restrict__ data, T * __restrict__ peer_recv, unsigned int * __restrict__ peer_flag,
        const T * __restrict__ my_recv, const unsigned int * __restrict__ my_flag, unsigned int * __restrict__ my_cnt,
        const int n, const int per, const int slot_stride, unsigned int * err) {
    __shared__ unsigned int token;
    const int b = blockIdx.x;
    const int c = b + int(threadIdx.x*gridDim.x);
    if (c < LP0029_MAX_BLOCKS) {
        const unsigned int t = my_cnt[c] + 1u;
        my_cnt[c] = t;
        if (threadIdx.x == 0) {
            token = t;
        }
    }
    __syncthreads();
    const int slot = (token & 1u) ? slot_stride : 0;
    const int i0   = b*per;
    const int i1   = min(i0 + per, n);
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        peer_recv[slot + i] = data[i];
    }
    __threadfence_system(); // data visible to the peer before the flag
    __syncthreads();
    if (threadIdx.x == 0) {
        *((volatile unsigned int *) peer_flag + b) = token;
        lp0199_wait(my_flag + b, token, err, 29, b, n*int(sizeof(T)/sizeof(float)));
        __threadfence();
    }
    __syncthreads();
    for (int i = i0 + threadIdx.x; i < i1; i += blockDim.x) {
        T v = data[i];
        Alex_C_T_ar_add(v, __ldcg(my_recv + slot + i));
        data[i] = v;
    }
}

template <typename T>
static void Alex_C_T_allreduce_f32_launch(alexct_p2p_ar * c, ggml_tensor * tensor, const int r, const int64_t ne, cudaStream_t stream) {
    constexpr int width = sizeof(T)/sizeof(float);
    const int n = int(ne/width);
    const Alex_C_T_ar_grid grid = Alex_C_T_ar_small_grid(n, c->lp0029_nsm);
    Alex_C_T_allreduce_f32<T><<<grid.blocks, Alex_C_T_ar_threads, 0, stream>>>(
        (T *) tensor->data, (T *) c->lp0029_recv[1 - r], c->lp0029_flag[1 - r],
        (const T *) c->lp0029_recv[r], c->lp0029_flag[r], c->lp0029_cnt[r], n, grid.per, int(c->lp0029_max/width), lp0199_err);
}
