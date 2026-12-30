// Alex_C_T Pascal Tier-3 FP32/FFMA fused matmul (Alex_C.T Pascal fork, D5 category "mmq", patch 0233).
// On Pascal sm_61 (no FP16/BF16 tensor cores, full-rate FP32 FFMA), ggml_cuda_mul_mat_cublas dequantizes F16/BF16
// weights into a full temporary F32 VRAM buffer before cublasSgemm. These zero-spill FFMA kernels convert F16/BF16
// on the fly into registers/SMEM with zero workspace, and stream skinny-M F32 matrices directly through warps:
//   - alex_c_t_ffma_stream<T, 16, R>: warp-streaming (8 KiB SMEM, 0 spills) for F16/BF16 N=9..48 (or M<=512, N<=64)
//     and skinny-M F32 routers (M<=512, N=9..48). R scales dynamically by SM count.
//   - alex_c_t_ffma_64x32<T>:  56 regs, 12 KiB SMEM, 0 spills, occ 4 for F16/BF16 N=49..96, M>512.
//   - alex_c_t_ffma_128x64<T>: 115 regs, 24 KiB SMEM, 0 spills, occ 2 for F16/BF16 N=97..160, M>512.
// Large dense shapes (N > 160) fall through to cuBLAS SGEMM. GGML_CUDA_FFMA_PASCAL=0 disables.

#include "alex-c-t-ffma.cuh"
#include "mmq-mode.cuh"
#include "../../convert.cuh"

#include <cstdint>
#include <cstdlib>
#include <type_traits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

template <typename T>
static __device__ __forceinline__ float2 act_ffma_pair(const T * p) {
    if constexpr (std::is_same_v<T, half>) {
        return __half22float2(*(const half2 *) p);
    } else if constexpr (std::is_same_v<T, nv_bfloat16>) {
        return ggml_cuda_cast<float2>(*(const nv_bfloat162 *) p);
    } else {
        return *(const float2 *) p;
    }
}

static __device__ __forceinline__ void act_ffma_store4(float * dst, int row, int M,
        float v0, float v1, float v2, float v3) {
    if (row + 3 < M && (((uintptr_t) (dst + row)) & 15u) == 0u) {
        *(float4 *) (dst + row) = make_float4(v0, v1, v2, v3);
    } else {
        if (row + 0 < M) dst[row + 0] = v0;
        if (row + 1 < M) dst[row + 1] = v1;
        if (row + 2 < M) dst[row + 2] = v2;
        if (row + 3 < M) dst[row + 3] = v3;
    }
}

// Warp-streaming fused F16/BF16/F32 x F32 GEMM (0 spills, 8 KiB SMEM)
template <typename T, int BN, int R>
__launch_bounds__(128, 4)
static __global__ void alex_c_t_ffma_stream(
        const T * __restrict__ W,
        const float * __restrict__ X,
        float * __restrict__ Y,
        int M, int N, int K,
        int64_t stride_w, int64_t stride_x, int64_t ldd) {
    constexpr int BK     = 128;
    constexpr int NWARPS = 4;
    __shared__ float Xs[BN][BK];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int row0 = (blockIdx.x * NWARPS + warp) * R;
    const int col0 = blockIdx.y * BN;
    const int xk   = lane * 4;

    float acc[R][BN];
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int j = 0; j < BN; ++j) {
            acc[r][j] = 0.0f;
        }
    }

    for (int k = 0; k < K; k += BK) {
#pragma unroll
        for (int p = 0; p < BN; p += NWARPS) {
            const int c  = p + warp;
            const int gc = col0 + c;
            const float4 xv = (gc < N)
                ? *(const float4 *) (X + (int64_t) gc * stride_x + k + xk)
                : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4 *) &Xs[c][xk] = xv;
        }
        __syncthreads();

        float w0[R], w1[R], w2[R], w3[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int gr = row0 + r;
            if (gr < M) {
                const T * wp = W + (int64_t) gr * stride_w + k + xk;
                if constexpr (sizeof(T) == 2) {
                    const uint2 v = *(const uint2 *) wp;
                    const T * vp  = (const T *) &v;
                    const float2 f0 = act_ffma_pair<T>(vp);
                    const float2 f1 = act_ffma_pair<T>(vp + 2);
                    w0[r] = f0.x; w1[r] = f0.y; w2[r] = f1.x; w3[r] = f1.y;
                } else {
                    const float4 v = *(const float4 *) wp;
                    w0[r] = v.x; w1[r] = v.y; w2[r] = v.z; w3[r] = v.w;
                }
            } else {
                w0[r] = w1[r] = w2[r] = w3[r] = 0.0f;
            }
        }

#pragma unroll
        for (int j = 0; j < BN; ++j) {
            const float4 xv = *(const float4 *) &Xs[j][xk];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r][j] = fmaf(w0[r], xv.x, acc[r][j]);
                acc[r][j] = fmaf(w1[r], xv.y, acc[r][j]);
                acc[r][j] = fmaf(w2[r], xv.z, acc[r][j]);
                acc[r][j] = fmaf(w3[r], xv.w, acc[r][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int gr = row0 + r;
        if (gr < M) {
#pragma unroll
            for (int j = 0; j < BN; ++j) {
                float v = acc[r][j];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                if (lane == 0 && col0 + j < N) {
                    Y[(int64_t) (col0 + j) * ldd + gr] = v;
                }
            }
        }
    }
}

// 64x32x16 fused F16/BF16 -> F32 tiled FFMA GEMM (56 regs, 12 KiB SMEM, 0 spills, occ 4)
template <typename T>
__launch_bounds__(128, 4)
static __global__ void alex_c_t_ffma_64x32(
        const T * __restrict__ W,
        const float * __restrict__ X,
        float * __restrict__ Y,
        int M, int N, int K,
        int64_t stride_w, int64_t stride_x, int64_t ldd) {
    constexpr int BM = 64;
    constexpr int BN = 32;
    constexpr int BK = 16;

    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int lm   = lane & 7;
    const int ln   = lane >> 3;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int a_r0 = tid >> 1;
    const int a_k0 = (tid & 1) * 8;
    const int b_c0 = tid >> 2;
    const int b_k0 = (tid & 3) * 4;

    auto load_tile = [&](int stage, int k_off) {
        if (bm + a_r0 < M) {
            const uint4 v = *(const uint4 *) (W + (int64_t) (bm + a_r0) * stride_w + k_off + a_k0);
            const T * vp  = (const T *) &v;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float2 f2 = act_ffma_pair<T>(vp + 2 * t);
                As[stage][a_k0 + 2 * t + 0][a_r0] = f2.x;
                As[stage][a_k0 + 2 * t + 1][a_r0] = f2.y;
            }
        } else {
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                As[stage][a_k0 + t][a_r0] = 0.0f;
            }
        }
        if (bn + b_c0 < N) {
            const float4 v = *(const float4 *) (X + (int64_t) (bn + b_c0) * stride_x + k_off + b_k0);
            Bs[stage][b_k0 + 0][b_c0] = v.x; Bs[stage][b_k0 + 1][b_c0] = v.y;
            Bs[stage][b_k0 + 2][b_c0] = v.z; Bs[stage][b_k0 + 3][b_c0] = v.w;
        } else {
            Bs[stage][b_k0 + 0][b_c0] = 0.0f; Bs[stage][b_k0 + 1][b_c0] = 0.0f;
            Bs[stage][b_k0 + 2][b_c0] = 0.0f; Bs[stage][b_k0 + 3][b_c0] = 0.0f;
        }
    };

    int stage = 0;
    load_tile(stage, 0);
    __syncthreads();

    const int m_off = wm * 32 + lm * 4;
    const int n_off = wn * 16 + ln * 4;

    for (int k = 0; k < K; k += BK) {
        const int  ns       = stage ^ 1;
        const bool has_next = (k + BK < K);
        uint4  pa16 = {0, 0, 0, 0};
        float4 pb   = {0.0f, 0.0f, 0.0f, 0.0f};
        if (has_next) {
            const int kn = k + BK;
            if (bm + a_r0 < M) {
                pa16 = *(const uint4 *) (W + (int64_t) (bm + a_r0) * stride_w + kn + a_k0);
            }
            if (bn + b_c0 < N) {
                pb = *(const float4 *) (X + (int64_t) (bn + b_c0) * stride_x + kn + b_k0);
            }
        }
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a = *(const float4 *) &As[stage][kk][m_off];
            const float4 b = *(const float4 *) &Bs[stage][kk][n_off];
            const float af[4] = { a.x, a.y, a.z, a.w };
            const float bf[4] = { b.x, b.y, b.z, b.w };
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
                }
            }
        }
        if (has_next) {
            const T * vp = (const T *) &pa16;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float2 f = act_ffma_pair<T>(vp + 2 * t);
                As[ns][a_k0 + 2 * t + 0][a_r0] = f.x;
                As[ns][a_k0 + 2 * t + 1][a_r0] = f.y;
            }
            Bs[ns][b_k0 + 0][b_c0] = pb.x; Bs[ns][b_k0 + 1][b_c0] = pb.y;
            Bs[ns][b_k0 + 2][b_c0] = pb.z; Bs[ns][b_k0 + 3][b_c0] = pb.w;
            __syncthreads();
            stage = ns;
        }
    }

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int col = bn + n_off + j;
        if (col < N) {
            act_ffma_store4(Y + (int64_t) col * ldd, bm + m_off, M,
                    acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
        }
    }
}

// 128x64x16 fused F16/BF16 -> F32 tiled FFMA GEMM (115 regs, 24 KiB SMEM, 0 spills, occ 2)
template <typename T>
__launch_bounds__(128, 2)
static __global__ void alex_c_t_ffma_128x64(
        const T * __restrict__ W,
        const float * __restrict__ X,
        float * __restrict__ Y,
        int M, int N, int K,
        int64_t stride_w, int64_t stride_x, int64_t ldd) {
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 16;

    __shared__ float As[2][BK][BM];
    __shared__ float Bs[2][BK][BN];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;
    const int wn   = warp & 1;
    const int lm   = lane & 7;
    const int ln   = lane >> 3;

    const int bm = blockIdx.x * BM;
    const int bn = blockIdx.y * BN;

    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const int a_r0 = tid >> 1;
    const int a_k0 = (tid & 1) * 8;
    const int b_c0 = tid >> 2;
    const int b_k0 = (tid & 3) * 4;

    auto load_tile = [&](int stage, int k_off) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int r  = a_r0 + p * 64;
            const int gr = bm + r;
            if (gr < M) {
                const uint4 v = *(const uint4 *) (W + (int64_t) gr * stride_w + k_off + a_k0);
                const T * vp  = (const T *) &v;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const float2 f2 = act_ffma_pair<T>(vp + 2 * t);
                    As[stage][a_k0 + 2 * t + 0][r] = f2.x;
                    As[stage][a_k0 + 2 * t + 1][r] = f2.y;
                }
            } else {
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    As[stage][a_k0 + t][r] = 0.0f;
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int c  = b_c0 + p * 32;
            const int gc = bn + c;
            if (gc < N) {
                const float4 v = *(const float4 *) (X + (int64_t) gc * stride_x + k_off + b_k0);
                Bs[stage][b_k0 + 0][c] = v.x; Bs[stage][b_k0 + 1][c] = v.y;
                Bs[stage][b_k0 + 2][c] = v.z; Bs[stage][b_k0 + 3][c] = v.w;
            } else {
                Bs[stage][b_k0 + 0][c] = 0.0f; Bs[stage][b_k0 + 1][c] = 0.0f;
                Bs[stage][b_k0 + 2][c] = 0.0f; Bs[stage][b_k0 + 3][c] = 0.0f;
            }
        }
    };

    int stage = 0;
    load_tile(stage, 0);
    __syncthreads();

    const int m_off0 = wm * 64 + lm * 4;
    const int n_off0 = wn * 32 + ln * 4;

    for (int k = 0; k < K; k += BK) {
        const int  ns       = stage ^ 1;
        const bool has_next = (k + BK < K);
        uint4  pa0 = {0, 0, 0, 0}, pa1 = {0, 0, 0, 0};
        float4 pb0 = {0.0f, 0.0f, 0.0f, 0.0f}, pb1 = {0.0f, 0.0f, 0.0f, 0.0f};
        if (has_next) {
            const int kn = k + BK;
            if (bm + a_r0 < M)      pa0 = *(const uint4 *) (W + (int64_t) (bm + a_r0) * stride_w + kn + a_k0);
            if (bm + a_r0 + 64 < M) pa1 = *(const uint4 *) (W + (int64_t) (bm + a_r0 + 64) * stride_w + kn + a_k0);
            if (bn + b_c0 < N)      pb0 = *(const float4 *) (X + (int64_t) (bn + b_c0) * stride_x + kn + b_k0);
            if (bn + b_c0 + 32 < N) pb1 = *(const float4 *) (X + (int64_t) (bn + b_c0 + 32) * stride_x + kn + b_k0);
        }
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
            const float4 a0 = *(const float4 *) &As[stage][kk][m_off0];
            const float4 a1 = *(const float4 *) &As[stage][kk][m_off0 + 32];
            const float4 b0 = *(const float4 *) &Bs[stage][kk][n_off0];
            const float4 b1 = *(const float4 *) &Bs[stage][kk][n_off0 + 16];
            const float af[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
            const float bf[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[i][j] = fmaf(af[i], bf[j], acc[i][j]);
                }
            }
        }
        if (has_next) {
            const T * vp0 = (const T *) &pa0;
            const T * vp1 = (const T *) &pa1;
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const float2 f0 = act_ffma_pair<T>(vp0 + 2 * t);
                const float2 f1 = act_ffma_pair<T>(vp1 + 2 * t);
                As[ns][a_k0 + 2 * t + 0][a_r0]      = f0.x;
                As[ns][a_k0 + 2 * t + 1][a_r0]      = f0.y;
                As[ns][a_k0 + 2 * t + 0][a_r0 + 64] = f1.x;
                As[ns][a_k0 + 2 * t + 1][a_r0 + 64] = f1.y;
            }
            Bs[ns][b_k0 + 0][b_c0]      = pb0.x; Bs[ns][b_k0 + 1][b_c0]      = pb0.y;
            Bs[ns][b_k0 + 2][b_c0]      = pb0.z; Bs[ns][b_k0 + 3][b_c0]      = pb0.w;
            Bs[ns][b_k0 + 0][b_c0 + 32] = pb1.x; Bs[ns][b_k0 + 1][b_c0 + 32] = pb1.y;
            Bs[ns][b_k0 + 2][b_c0 + 32] = pb1.z; Bs[ns][b_k0 + 3][b_c0 + 32] = pb1.w;
            __syncthreads();
            stage = ns;
        }
    }

#pragma unroll
    for (int jb = 0; jb < 2; ++jb) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int col = bn + n_off0 + jb * 16 + jj;
            if (col < N) {
                const int j = jb * 4 + jj;
                float * dst_col = Y + (int64_t) col * ldd;
                act_ffma_store4(dst_col, bm + m_off0,      M, acc[0][j], acc[1][j], acc[2][j], acc[3][j]);
                act_ffma_store4(dst_col, bm + m_off0 + 32, M, acc[4][j], acc[5][j], acc[6][j], acc[7][j]);
            }
        }
    }
}

static bool alex_c_t_ffma_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_FFMA_PASCAL");
        return pascal_mmq_arithmetic_enabled() && PASCAL_ON("0233", !(e && atoi(e) == 0));
    }();
    return v;
}

template <typename T>
static bool alex_c_t_launch_ffma_16bit(const T * W, const float * X, float * Y,
        int M, int N, int K, int64_t stride_w, int64_t stride_x, int64_t ldd,
        int nsm, uintptr_t w_addr, cudaStream_t stream) {
    if (N <= 48 || (M <= 512 && N <= 64)) {
        if (K % 128 != 0 || (w_addr & 7u) != 0u || (stride_w * (int64_t) sizeof(T)) % 8 != 0) {
            return false;
        }
        if (M >= 16 * nsm) {
            const dim3 grid((M + 15) / 16, (N + 15) / 16, 1);
            alex_c_t_ffma_stream<T, 16, 4><<<grid, 128, 0, stream>>>(W, X, Y, M, N, K, stride_w, stride_x, ldd);
        } else {
            const dim3 grid((M + 7) / 8, (N + 15) / 16, 1);
            alex_c_t_ffma_stream<T, 16, 2><<<grid, 128, 0, stream>>>(W, X, Y, M, N, K, stride_w, stride_x, ldd);
        }
        return true;
    }
    if (M > 512 && N <= 160) {
        if (K % 16 != 0 || (w_addr & 15u) != 0u || (stride_w * (int64_t) sizeof(T)) % 16 != 0) {
            return false;
        }
        if (N <= 96) {
            const dim3 grid((M + 63) / 64, (N + 31) / 32, 1);
            alex_c_t_ffma_64x32<T><<<grid, 128, 0, stream>>>(W, X, Y, M, N, K, stride_w, stride_x, ldd);
        } else {
            const dim3 grid((M + 127) / 128, (N + 63) / 64, 1);
            alex_c_t_ffma_128x64<T><<<grid, 128, 0, stream>>>(W, X, Y, M, N, K, stride_w, stride_x, ldd);
        }
        return true;
    }
    return false;
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

bool ggml_cuda_alex_c_t_ffma_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#else
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }
    const bool is_f16  = src0->type == GGML_TYPE_F16;
    const bool is_bf16 = src0->type == GGML_TYPE_BF16;
    const bool is_f32  = src0->type == GGML_TYPE_F32;
    if (!is_f16 && !is_bf16 && !is_f32) {
        return false;
    }

    const auto & dev = ggml_cuda_info().devices[ctx.device];
    if (dev.cc != GGML_CUDA_CC_DP4A || !alex_c_t_ffma_enabled()) {
        return false;
    }

    const int64_t M = src0->ne[1], K = src0->ne[0], N = src1->ne[1];
    if (N < 9 || N > 160 || M < 1 || K < 16 || src1->ne[0] != K ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) {
        return false;
    }

    const size_t ts0 = ggml_type_size(src0->type);
    if (src0->nb[0] != ts0 || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) ||
            src0->nb[1] % ts0 != 0 || src1->nb[1] % 16 != 0 || dst->nb[1] % sizeof(float) != 0 ||
            (((uintptr_t) src1->data) & 15u) != 0u) {
        return false;
    }

    const int64_t stride_w = (int64_t) (src0->nb[1] / ts0);
    const int64_t stride_x = (int64_t) (src1->nb[1] / sizeof(float));
    const int64_t ldd      = (int64_t) (dst->nb[1]  / sizeof(float));
    const uintptr_t w_addr = (uintptr_t) src0->data;
    cudaStream_t stream    = ctx.stream();

    bool launched = false;
    if (is_f16) {
        launched = alex_c_t_launch_ffma_16bit<half>((const half *) src0->data, (const float *) src1->data, (float *) dst->data,
                (int) M, (int) N, (int) K, stride_w, stride_x, ldd, dev.nsm, w_addr, stream);
    } else if (is_bf16) {
        launched = alex_c_t_launch_ffma_16bit<nv_bfloat16>((const nv_bfloat16 *) src0->data, (const float *) src1->data, (float *) dst->data,
                (int) M, (int) N, (int) K, stride_w, stride_x, ldd, dev.nsm, w_addr, stream);
    } else {
        if (M <= 512 && N <= 48 && K % 128 == 0 && (w_addr & 15u) == 0u && (src0->nb[1] % 16 == 0)) {
            const dim3 grid((M + 7) / 8, (N + 15) / 16, 1);
            alex_c_t_ffma_stream<float, 16, 2><<<grid, 128, 0, stream>>>(
                    (const float *) src0->data, (const float *) src1->data, (float *) dst->data,
                    (int) M, (int) N, (int) K, stride_w, stride_x, ldd);
            launched = true;
        }
    }

    if (!launched) {
        return false;
    }
    PASCAL_FIRED("0233");
    PASCAL_FIRED_MODE("mmq-arithmetic", "fp32");
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}
