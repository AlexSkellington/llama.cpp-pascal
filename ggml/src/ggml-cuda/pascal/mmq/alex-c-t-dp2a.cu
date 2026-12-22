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

// one warp per 32 values: scale = max |x| / 32767, q = round(x / scale)
static __global__ void alex_c_t_quantize_q16(const float * __restrict__ x, block_q16_alex_c_t * __restrict__ y,
        const int64_t ne10, const int64_t s11, const int64_t n_blocks) {
    const int64_t ib = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    if (ib >= n_blocks) {
        return;
    }
    const int lane = threadIdx.x % WARP_SIZE;
    const int64_t nb_row = ne10 / QK16_ALEX_C_T;
    const int64_t col = ib / nb_row;
    const int64_t kb  = ib % nb_row;
    const float v = x[col * s11 + kb * QK16_ALEX_C_T + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off, WARP_SIZE));
    }
    const float d  = amax / 32767.0f;
    const int   q  = amax == 0.0f ? 0 : max(-32767, min(32767, __float2int_rn(v / d)));
    block_q16_alex_c_t & b = y[ib];
    b.qs[lane] = (int16_t) q;
    if (lane == 0) {
        b.d = d;
    }
}

static __global__ void __launch_bounds__(ACT_DP2A_THREADS, 2) alex_c_t_mul_mat_dp2a_q8_0(
        const char * __restrict__ w, const block_q16_alex_c_t * __restrict__ a, float * __restrict__ dst,
        const int M, const int N, const int K, const int64_t nb01, const int64_t ldd) {
    __shared__ int   w_qs[ACT_DP2A_TM][ACT_DP2A_TK/4 + 1];
    __shared__ float w_d [ACT_DP2A_TM][ACT_DP2A_KB];
    __shared__ int   a_qs[ACT_DP2A_TN][ACT_DP2A_TK/2 + 1];
    __shared__ float a_d [ACT_DP2A_TN][ACT_DP2A_KB];

    const int tid  = threadIdx.x;
    const int tr   = tid % WARP_SIZE;               // rows tr + 32*i
    const int tc   = (tid / WARP_SIZE) * 8;         // columns tc .. tc+7
    const int row0 = blockIdx.x * ACT_DP2A_TM;
    const int col0 = blockIdx.y * ACT_DP2A_TN;
    const int nb_k = K / QK8_0;                     // blocks per weight row and per activation column

    float acc[4][8] = {{0.0f}};

    for (int k0 = 0; k0 < K; k0 += ACT_DP2A_TK) {
        const int kb0 = k0 / QK8_0;

        // weights: 128 rows x 4 blocks x 8 words; the Q8_0 quants are 2-byte aligned
        for (int idx = tid; idx < ACT_DP2A_TM * ACT_DP2A_KB * 8; idx += ACT_DP2A_THREADS) {
            const int j   = idx % 8;
            const int b   = (idx / 8) % ACT_DP2A_KB;
            const int r   = idx / (8 * ACT_DP2A_KB);
            int v = 0;
            if (row0 + r < M) {
                const block_q8_0 * bx = (const block_q8_0 *) (w + (int64_t) (row0 + r) * nb01) + kb0 + b;
                const uint16_t * q16 = (const uint16_t *) bx->qs;
                v = (int) q16[2*j] | ((int) q16[2*j + 1] << 16);
                if (j == 0) {
                    w_d[r][b] = __half2float(bx->d);
                }
            } else if (j == 0) {
                w_d[r][b] = 0.0f;
            }
            w_qs[r][b*8 + j] = v;
        }
        // activations: 64 columns x 4 blocks x 16 words
        for (int idx = tid; idx < ACT_DP2A_TN * ACT_DP2A_KB * 16; idx += ACT_DP2A_THREADS) {
            const int j = idx % 16;
            const int b = (idx / 16) % ACT_DP2A_KB;
            const int c = idx / (16 * ACT_DP2A_KB);
            int v = 0;
            if (col0 + c < N) {
                const block_q16_alex_c_t * by = a + (int64_t) (col0 + c) * nb_k + kb0 + b;
                v = ((const int *) by->qs)[j];
                if (j == 0) {
                    a_d[c][b] = by->d;
                }
            } else if (j == 0) {
                a_d[c][b] = 0.0f;
            }
            a_qs[c][b*16 + j] = v;
        }
        __syncthreads();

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
                dst[(int64_t) col * ldd + row] = acc[i][jc];
            }
        }
    }
}

static int alex_c_t_dp2a_min_batch() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_DP2A_PREFILL");
        return e ? atoi(e) : 0;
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
    cudaStream_t stream = ctx.stream();
    const int64_t n_blocks = N * (K / QK16_ALEX_C_T);
    ggml_cuda_pool_alloc<block_q16_alex_c_t> q(ctx.pool(), n_blocks);
    {
        const int64_t threads = n_blocks * WARP_SIZE;
        const int64_t grid = (threads + 255) / 256;
        alex_c_t_quantize_q16<<<grid, 256, 0, stream>>>((const float *) src1->data, q.get(), K,
                src1->nb[1] / sizeof(float), n_blocks);
    }
    const dim3 grid((M + ACT_DP2A_TM - 1) / ACT_DP2A_TM, (N + ACT_DP2A_TN - 1) / ACT_DP2A_TN, 1);
    alex_c_t_mul_mat_dp2a_q8_0<<<grid, ACT_DP2A_THREADS, 0, stream>>>((const char *) src0->data, q.get(),
            (float *) dst->data, (int) M, (int) N, (int) K, src0->nb[1], dst->nb[1] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}
