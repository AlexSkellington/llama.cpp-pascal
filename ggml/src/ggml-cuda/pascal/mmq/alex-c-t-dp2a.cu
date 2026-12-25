// Alex_C_T DP2A prefill matmul (Alex_C.T Pascal fork, D5 category "mmq"). Opt-in: GGML_CUDA_DP2A_PREFILL=1.
//
// dst[n][m] = sum_k W[m][k] * x[n][k] with W in Q8_0 (int8, one half scale per 32) and x quantized here to int16 with
// one float scale per 32 (block_q16_alex_c_t). The inner step takes one int8 weight word w (4 weights) and two int16
// activation words (4 values): s = __dp2a_lo(a0, w, s); s = __dp2a_hi(a1, w, s), then one scale multiply per 32
// weights. A 32-product block sum stays below 32 * 127 * 32767 < 2^31.
//
// Tile (the reviewer's best standalone shape on a P5000, 13.18 TOPS): 128 weight rows x 64 activation columns per
// 256-thread block, 4 x 8 outputs per thread, K staged 128 at a time, 35.75 KiB shared memory, occupancy 2. A thread
// owns rows tr, tr+32, tr+64, tr+96 (tr = lane) and 8 consecutive columns of its warp, so weight reads are
// conflict-free (row stride 33 words) and activation reads are warp broadcasts.
#include "alex-c-t-dp2a.cuh"

#include <algorithm>
#include <cstdlib>

#define ACT_DP2A_TM      128   // weight rows per block
#define ACT_DP2A_TN       64   // activation columns per block
#define ACT_DP2A_TK      128   // k values per shared-memory stage (4 blocks of 32)
#define ACT_DP2A_THREADS 256
#define ACT_DP2A_KB      (ACT_DP2A_TK / 32)

static __device__ __forceinline__ int alex_c_t_dp2a_lo(const int a, const int w, const int c) {
#if __CUDA_ARCH__ >= 610 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __dp2a_lo(a, w, c);
#else
    return c + (int) (int16_t) (a & 0xFFFF) * (int) (int8_t) (w & 0xFF) + (int) (int16_t) (a >> 16) * (int) (int8_t) ((w >> 8) & 0xFF);
#endif
}

static __device__ __forceinline__ int alex_c_t_dp2a_hi(const int a, const int w, const int c) {
#if __CUDA_ARCH__ >= 610 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return __dp2a_hi(a, w, c);
#else
    return c + (int) (int16_t) (a & 0xFFFF) * (int) (int8_t) ((w >> 16) & 0xFF) + (int) (int16_t) (a >> 16) * (int) (int8_t) (w >> 24);
#endif
}

// one warp per 32 values: scale = max |x| / 32767, q = round(x / scale). Values and scales go to separate arrays
// (q [N][K] int16, d [N][K/32]) so that the matmul reads a column's 128-value stage as four 16-byte loads.
static __global__ void alex_c_t_quantize_q16(const float * __restrict__ x, int16_t * __restrict__ q, float * __restrict__ d,
        const int ne10, const int s11, const int n_blocks) {
    const int ib = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    if (ib >= n_blocks) {
        return;
    }
    const int lane   = threadIdx.x % WARP_SIZE;
    const int nb_row = ne10 / QK16_ALEX_C_T;
    const int col    = ib / nb_row;
    const int kb     = ib - col * nb_row;
    const float v = x[(int64_t) col * s11 + kb * QK16_ALEX_C_T + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off, WARP_SIZE));
    }
    const float scale = amax / 32767.0f;
    const int   qv    = amax == 0.0f ? 0 : max(-32767, min(32767, __float2int_rn(v / scale)));
    q[(int64_t) ib * QK16_ALEX_C_T + lane] = (int16_t) qv;
    if (lane == 0) {
        d[ib] = scale;
    }
}

// A row's 128-value stage is 4 Q8_0 blocks = 136 bytes = 17 x 8 bytes, 8-byte aligned because K % 128 == 0 (so the row
// stride, a multiple of 136, and the stage offset are). Each of the two threads of a row reads 9 uint2 (rev 3; 17 4-byte
// loads each before): the first uint2 0..8 (words 0..17), the second uint2 8..16 (words 16..33), and needs words
// 0..16 and 17..33 of them.
static __device__ __forceinline__ void alex_c_t_dp2a_fetch_w(uint2 (&w)[9], const uint2 * w_stage, const int lh) {
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        w[i] = __ldg(w_stage + 8*lh + i);
    }
}

static __device__ __forceinline__ void alex_c_t_dp2a_store(const uint2 (&w)[9], const int4 * a_src, const float * d_src,
        const int lh, const int lr, const int lc, const int lb,
        int (*w_qs)[ACT_DP2A_TK/4 + 1], float (*w_d)[ACT_DP2A_KB], int (*a_qs)[ACT_DP2A_TK/2 + 1], float (*a_d)[ACT_DP2A_KB]) {
    // this thread's two consecutive Q8_0 blocks, 68 bytes from a 4-byte aligned start: d0 | qs0 (2-byte aligned) | d1 | qs1
    unsigned v[17];
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        const unsigned lo = (i     % 2 == 0) ? w[i/2].x       : w[i/2].y;         // word i of the 18 this thread read
        const unsigned hi = ((i+1) % 2 == 0) ? w[(i+1)/2].x   : w[(i+1)/2].y;     // word i + 1
        v[i] = lh == 0 ? lo : hi;
    }
    int4 a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = __ldg(a_src + i);
    }
    const float d = __ldg(d_src);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w_qs[lr][2*lh*8 + j]     = (int) __byte_perm(v[j], v[j + 1], 0x5432);
        w_qs[lr][2*lh*8 + 8 + j] = (int) v[9 + j];
    }
    w_d[lr][2*lh + 0] = __half2float(__ushort_as_half((unsigned short) (v[0] & 0xFFFF)));
    w_d[lr][2*lh + 1] = __half2float(__ushort_as_half((unsigned short) (v[8] >> 16)));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a_qs[lc][lb*16 + 4*i + 0] = a[i].x;
        a_qs[lc][lb*16 + 4*i + 1] = a[i].y;
        a_qs[lc][lb*16 + 4*i + 2] = a[i].z;
        a_qs[lc][lb*16 + 4*i + 3] = a[i].w;
    }
    a_d[lc][lb] = d;
}

// prefetch: the weights of the next stage are read from global memory into registers while the current one is computed
// (rev 3, the reviewer's second suggestion; registers, not a second shared stage, which would not fit twice per SM).
// The activations (4 x 16 bytes per thread) are still read at the stage: holding them too spilled registers.
template <bool prefetch>
static __global__ void __launch_bounds__(ACT_DP2A_THREADS, 2) alex_c_t_mul_mat_dp2a_q8_0(
        const char * __restrict__ w, const int16_t * __restrict__ aq, const float * __restrict__ ad, float * __restrict__ dst,
        const int M, const int N, const int K, const int nb01, const int ldd) {
    __shared__ int   w_qs[ACT_DP2A_TM][ACT_DP2A_TK/4 + 1];
    __shared__ float w_d [ACT_DP2A_TM][ACT_DP2A_KB];
    __shared__ int   a_qs[ACT_DP2A_TN][ACT_DP2A_TK/2 + 1];
    __shared__ float a_d [ACT_DP2A_TN][ACT_DP2A_KB];

    const int tid  = threadIdx.x;
    const int tr   = tid % WARP_SIZE;               // compute: rows tr + 32*i
    const int tc   = (tid / WARP_SIZE) * 8;         // compute: columns tc .. tc+7
    const int row0 = blockIdx.x * ACT_DP2A_TM;
    const int col0 = blockIdx.y * ACT_DP2A_TN;
    const int nb_k = K / QK8_0;

    // loads: thread -> (weight row lr, half lh of its stage) and (activation column lc, block lb). Rows and columns
    // past the matrix are clamped to its last one, so the loops have no bounds tests; their results are never written.
    const int lr = tid >> 1;
    const int lh = tid & 1;
    const int lc = tid >> 2;
    const int lb = tid & 3;
    const char    * w_row = w  + min(row0 + lr, M - 1) * nb01;
    const int       a_col = min(col0 + lc, N - 1);
    const int4    * a_row = (const int4 *) (aq + a_col * K) + 4*lb;   // 4 x 16 bytes = this thread's 32 values
    const float   * d_row = ad + a_col * nb_k + lb;

    float acc[4][8] = {{0.0f}};

    uint2 wst[9];
    if constexpr (prefetch) {
        alex_c_t_dp2a_fetch_w(wst, (const uint2 *) w_row, lh);
    }
    for (int k0 = 0; k0 < K; k0 += ACT_DP2A_TK) {
        const int kb0 = k0 / QK8_0;
        if constexpr (!prefetch) {
            alex_c_t_dp2a_fetch_w(wst, (const uint2 *) (w_row + kb0 * (int) sizeof(block_q8_0)), lh);
        }
        alex_c_t_dp2a_store(wst, a_row + k0 / 8, d_row + kb0, lh, lr, lc, lb, w_qs, w_d, a_qs, a_d);
        __syncthreads();
        if constexpr (prefetch) {
            const int kbn = min(k0 + ACT_DP2A_TK, K - ACT_DP2A_TK) / QK8_0;   // the last stage reads itself again, unused
            alex_c_t_dp2a_fetch_w(wst, (const uint2 *) (w_row + kbn * (int) sizeof(block_q8_0)), lh);
        }

        // one 32-value block at a time (not unrolled: 32 block sums + 32 accumulators stay in registers, no spills)
#pragma unroll 1
        for (int b = 0; b < ACT_DP2A_KB; ++b) {
            int isum[4][8] = {{0}};
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int wv[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    wv[i] = w_qs[tr + 32*i][b*8 + q];
                }
#pragma unroll
                for (int jc = 0; jc < 8; ++jc) {
                    const int a0 = a_qs[tc + jc][b*16 + 2*q];
                    const int a1 = a_qs[tc + jc][b*16 + 2*q + 1];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        isum[i][jc] = alex_c_t_dp2a_lo(a0, wv[i], isum[i][jc]);
                        isum[i][jc] = alex_c_t_dp2a_hi(a1, wv[i], isum[i][jc]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float dw = w_d[tr + 32*i][b];
#pragma unroll
                for (int jc = 0; jc < 8; ++jc) {
                    acc[i][jc] += dw * a_d[tc + jc][b] * (float) isum[i][jc];
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int jc = 0; jc < 8; ++jc) {
        const int col = col0 + tc + jc;
        if (col >= N) {
            break;
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = row0 + tr + 32*i;
            if (row < M) {
                dst[col * ldd + row] = acc[i][jc];
            }
        }
    }
}

// GGML_CUDA_DP2A_PREFILL_PREFETCH=0 turns the register prefetch of the next stage off (on by default with the switch)
static bool alex_c_t_dp2a_prefetch() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_DP2A_PREFILL_PREFETCH");
        return e == nullptr || atoi(e) != 0;
    }();
    return v;
}

static int alex_c_t_dp2a_min_batch() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_DP2A_PREFILL");
        const int    n = e ? atoi(e) : 0;
        return PASCAL_ON("0221", n > 0) ? std::max(n, 1) : 0;
    }();
    return v;
}

bool ggml_cuda_alex_c_t_dp2a_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
    const int on = alex_c_t_dp2a_min_batch();
    if (on <= 0) {
        return false;
    }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#else
    // =1 takes batches of 64 columns and more; a larger value is the smallest batch it takes
    const int64_t min_batch = on == 1 ? 64 : on;
    const int64_t M = src0->ne[1], K = src0->ne[0], N = src1->ne[1];
    if (src0->type != GGML_TYPE_Q8_0 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            N < min_batch || K % ACT_DP2A_TK != 0 || src1->ne[0] != K ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            !ggml_is_contiguous(src0) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            M > INT32_MAX || N > INT32_MAX || K > INT32_MAX ||
            ggml_cuda_info().devices[ctx.device].cc < 610 || GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    // 32-bit index math in the kernels: weights, activations and output must each stay below 2^31 bytes; a stage is
    // read as 8-byte words, so rows and the base need 8-byte alignment (rows are, since K % 128 == 0)
    const int64_t nb01 = src0->nb[1];
    const int64_t ldd  = dst->nb[1] / sizeof(float);
    if (M * nb01 >= INT32_MAX || N * K * (int64_t) sizeof(int16_t) >= INT32_MAX || N * ldd >= INT32_MAX ||
            nb01 % 8 != 0 || (uintptr_t) src0->data % 8 != 0) {
        return false;
    }
    cudaStream_t stream = ctx.stream();
    const int64_t n_blocks = N * (K / QK16_ALEX_C_T);
    ggml_cuda_pool_alloc<int16_t> q(ctx.pool(), N * K);
    ggml_cuda_pool_alloc<float>   d(ctx.pool(), n_blocks);
    {
        const int64_t grid = (n_blocks * WARP_SIZE + 255) / 256;
        alex_c_t_quantize_q16<<<grid, 256, 0, stream>>>((const float *) src1->data, q.get(), d.get(), (int) K,
                (int) (src1->nb[1] / sizeof(float)), (int) n_blocks);
    }
    const dim3 grid((M + ACT_DP2A_TM - 1) / ACT_DP2A_TM, (N + ACT_DP2A_TN - 1) / ACT_DP2A_TN, 1);
    PASCAL_FIRED("0221");
    if (alex_c_t_dp2a_prefetch()) {
        alex_c_t_mul_mat_dp2a_q8_0<true><<<grid, ACT_DP2A_THREADS, 0, stream>>>((const char *) src0->data, q.get(), d.get(),
                (float *) dst->data, (int) M, (int) N, (int) K, (int) nb01, (int) ldd);
    } else {
        alex_c_t_mul_mat_dp2a_q8_0<false><<<grid, ACT_DP2A_THREADS, 0, stream>>>((const char *) src0->data, q.get(), d.get(),
                (float *) dst->data, (int) M, (int) N, (int) K, (int) nb01, (int) ldd);
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}
