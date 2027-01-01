// Alex_C_T DP2A prefill matmul (Alex_C.T Pascal fork, D5 category "mmq").
// - Patch 0221 (W8A16): Q8_0 x int16 activations (opt-in via GGML_CUDA_DP2A_PREFILL=1).
// - Patch 0232 (W4A16 + activation-aware A16 dispatch): extends the 128x64 occupancy-2 DP2A tile to 4-bit weights
//   (Q4_0, Q4_K, IQ4_XS) and supports both F32 and native F16 activations (automatically routing native F16
//   activations on supported 4/8-bit weights to DP2A instead of down-quantizing to A8 or falling back to FP32).
//
// Inner step: one int8 weight word w (4 signed/unsigned-4bit weights) and two int16 activation words (4 values):
//   s = __dp2a_lo(a0, w, s); s = __dp2a_hi(a1, w, s);
// A 32-product block sum stays below 32 * 127 * 32767 < 2^31 (zero int32 overflow).
#include "alex-c-t-dp2a.cuh"
#include "mmq-mode.cuh"
#include "../../dequantize.cuh"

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

// Quantize F32 or F16 activations to int16 (q [N][K]), float scale (d [N][K/32]), and optional float block sum
// (s [N][K/32], used by asymmetric formats like Q4_K so dmin * m * sum(x) needs zero extra global reads).
template <typename T_src1, bool need_sum>
static __global__ void alex_c_t_quantize_q16(const T_src1 * __restrict__ x, int16_t * __restrict__ q,
        float * __restrict__ d, float * __restrict__ s,
        const int ne10, const int s11, const int n_blocks) {
    const int ib = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
    if (ib >= n_blocks) {
        return;
    }
    const int lane   = threadIdx.x % WARP_SIZE;
    const int nb_row = ne10 / QK16_ALEX_C_T;
    const int col    = ib / nb_row;
    const int kb     = ib - col * nb_row;
    const float v = ggml_cuda_cast<float>(x[(int64_t) col * s11 + kb * QK16_ALEX_C_T + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off, WARP_SIZE));
    }
    const float scale = amax / 32767.0f;
    const int   qv    = amax == 0.0f ? 0 : max(-32767, min(32767, __float2int_rn(v / scale)));
    q[(int64_t) ib * QK16_ALEX_C_T + lane] = (int16_t) qv;
    if constexpr (need_sum) {
        float sum = v;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            sum += __shfl_xor_sync(0xFFFFFFFF, sum, off, WARP_SIZE);
        }
        if (lane == 0) {
            d[ib] = scale;
            s[ib] = sum;
        }
    } else {
        if (lane == 0) {
            d[ib] = scale;
        }
    }
}

// ---- Shared activation stage loader (4 x 16 bytes = 32 int16 values per thread) ----
template <bool need_sum>
static __device__ __forceinline__ void alex_c_t_dp2a_load_a(
        const int4 * a_src, const float * d_src, const float * s_src,
        const int lc, const int lb,
        int (*a_qs)[ACT_DP2A_TK/2 + 1], float (*a_d)[ACT_DP2A_KB], float (*a_s)[ACT_DP2A_KB]) {
    int4 a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a[i] = __ldg(a_src + i);
    }
    const float d = __ldg(d_src);
    const float s = need_sum ? __ldg(s_src) : 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        a_qs[lc][lb*16 + 4*i + 0] = a[i].x;
        a_qs[lc][lb*16 + 4*i + 1] = a[i].y;
        a_qs[lc][lb*16 + 4*i + 2] = a[i].z;
        a_qs[lc][lb*16 + 4*i + 3] = a[i].w;
    }
    a_d[lc][lb] = d;
    if constexpr (need_sum) {
        a_s[lc][lb] = s;
    }
}

// ---- Q8_0 (W8A16, patch 0221) stage loader ----
static __device__ __forceinline__ void alex_c_t_dp2a_fetch_w_q8_0(uint2 (&w)[9], const uint2 * w_stage, const int lh) {
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        w[i] = __ldg(w_stage + 8*lh + i);
    }
}

static __device__ __forceinline__ void alex_c_t_dp2a_store_q8_0(const uint2 (&w)[9],
        const int lh, const int lr,
        int (*w_qs)[ACT_DP2A_TK/4 + 1], float (*w_d)[ACT_DP2A_KB]) {
    unsigned v[17];
#pragma unroll
    for (int i = 0; i < 17; ++i) {
        const unsigned lo = (i     % 2 == 0) ? w[i/2].x       : w[i/2].y;
        const unsigned hi = ((i+1) % 2 == 0) ? w[(i+1)/2].x   : w[(i+1)/2].y;
        v[i] = lh == 0 ? lo : hi;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        w_qs[lr][2*lh*8 + j]     = (int) __byte_perm(v[j], v[j + 1], 0x5432);
        w_qs[lr][2*lh*8 + 8 + j] = (int) v[9 + j];
    }
    w_d[lr][2*lh + 0] = __half2float(__ushort_as_half((unsigned short) (v[0] & 0xFFFF)));
    w_d[lr][2*lh + 1] = __half2float(__ushort_as_half((unsigned short) (v[8] >> 16)));
}

// ---- Q4_0 (W4A16, patch 0232) stage loader: 4 blocks = 72 B -> 2 threads x 9 aligned uint32 loads (36 B) ----
static __device__ __forceinline__ void alex_c_t_dp2a_fetch_w_q4_0(uint32_t (&v)[9], const char * w_stage, const int lh) {
    const uint32_t * p = (const uint32_t *) (w_stage + lh * 36);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        v[i] = __ldg(p + i);
    }
}

static __device__ __forceinline__ void alex_c_t_dp2a_store_q4_0(const uint32_t (&v)[9],
        const int lh, const int lr,
        int (*w_qs)[ACT_DP2A_TK/4 + 1], float (*w_d)[ACT_DP2A_KB]) {
    // Block 0 (bytes 0..17): d0 in v[0]&0xFFFF, qs0 in bytes 2..17 via __byte_perm(v[j], v[j+1], 0x5432)
    // Block 1 (bytes 18..35): d1 in v[4]>>16, qs1 in v[5..8]
    w_d[lr][2*lh + 0] = __half2float(__ushort_as_half((unsigned short) (v[0] & 0xFFFF)));
    w_d[lr][2*lh + 1] = __half2float(__ushort_as_half((unsigned short) (v[4] >> 16)));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t q0 = __byte_perm(v[j], v[j + 1], 0x5432);
        const int lo0 = (int) (q0 & 0x0F0F0F0Fu);
        const int hi0 = (int) ((q0 >> 4) & 0x0F0F0F0Fu);
#if __CUDA_ARCH__ >= 610 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        w_qs[lr][2*lh*8 + 0 + j] = (int) __vsub4(lo0, 0x08080808);
        w_qs[lr][2*lh*8 + 4 + j] = (int) __vsub4(hi0, 0x08080808);
#else
        w_qs[lr][2*lh*8 + 0 + j] = (int) ((lo0 - 0x08080808) & 0xFFFFFFFF);
        w_qs[lr][2*lh*8 + 4 + j] = (int) ((hi0 - 0x08080808) & 0xFFFFFFFF);
#endif
        const uint32_t q1 = v[5 + j];
        const int lo1 = (int) (q1 & 0x0F0F0F0Fu);
        const int hi1 = (int) ((q1 >> 4) & 0x0F0F0F0Fu);
#if __CUDA_ARCH__ >= 610 && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        w_qs[lr][2*lh*8 +  8 + j] = (int) __vsub4(lo1, 0x08080808);
        w_qs[lr][2*lh*8 + 12 + j] = (int) __vsub4(hi1, 0x08080808);
#else
        w_qs[lr][2*lh*8 +  8 + j] = (int) ((lo1 - 0x08080808) & 0xFFFFFFFF);
        w_qs[lr][2*lh*8 + 12 + j] = (int) ((hi1 - 0x08080808) & 0xFFFFFFFF);
#endif
    }
}

// ---- IQ4_XS (W4A16, patch 0232) stage loader: half of a 256-weight super-block (128 weights) ----
static __device__ __forceinline__ int2 act_dp2a_iq4nl_unpack(const uint32_t q4) {
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t byte = (q4 >> (8 * i)) & 0xFFu;
        lo |= ((uint32_t) (uint8_t) kvalues_iq4nl[byte & 0xFu]) << (8 * i);
        hi |= ((uint32_t) (uint8_t) kvalues_iq4nl[byte >> 4])   << (8 * i);
    }
    return make_int2((int) lo, (int) hi);
}

struct act_dp2a_iq4_xs_reg {
    uint2    hdr;   // d (u16), scales_h (u16), scales_l[4] (u32)
    uint32_t q[8];  // 2 sub-blocks x 16 bytes = 32 bytes (64 weights)
};

static __device__ __forceinline__ void alex_c_t_dp2a_fetch_w_iq4_xs(act_dp2a_iq4_xs_reg & r,
        const char * w_row, const int k0, const int lh) {
    const int sb  = k0 / QK_K;
    const int sub = (k0 / ACT_DP2A_TK) & 1; // 0 -> sub-blocks 0..3, 1 -> sub-blocks 4..7
    const char * blk = w_row + sb * (int) sizeof(block_iq4_xs);
    r.hdr = __ldg((const uint2 *) blk);
    const int ib0 = sub * 4 + 2 * lh;
    const uint32_t * qp = (const uint32_t *) (blk + 8 + ib0 * 16);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.q[i] = __ldg(qp + i);
    }
}

static __device__ __forceinline__ void alex_c_t_dp2a_store_iq4_xs(const act_dp2a_iq4_xs_reg & r,
        const int k0, const int lh, const int lr,
        int (*w_qs)[ACT_DP2A_TK/4 + 1], float (*w_d)[ACT_DP2A_KB]) {
    const int sub = (k0 / ACT_DP2A_TK) & 1;
    const int ib0 = sub * 4 + 2 * lh;
    const float d = __half2float(__ushort_as_half((unsigned short) (r.hdr.x & 0xFFFF)));
    const uint32_t sh = r.hdr.x >> 16;
    const uint32_t sl = r.hdr.y;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int ib = ib0 + b;
        const int ls = ((sl >> (4 * ib)) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
        w_d[lr][2*lh + b] = d * (float) (ls - 32);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = act_dp2a_iq4nl_unpack(r.q[4*b + j]);
            w_qs[lr][2*lh*8 + 8*b + 0 + j] = v.x;
            w_qs[lr][2*lh*8 + 8*b + 4 + j] = v.y;
        }
    }
}

// ---- Q4_K (W4A16, patch 0232) stage loader: half of a 256-weight super-block (128 weights) ----
struct act_dp2a_q4_k_reg {
    uint32_t dm;     // half2 (d, dmin)
    uint32_t sc[3];  // scales[12]
    uint32_t q[8];   // 32 bytes = 64 weights (low nibbles = sub-block 2*j, high = 2*j+1)
};

static __device__ __forceinline__ void alex_c_t_dp2a_fetch_w_q4_k(act_dp2a_q4_k_reg & r,
        const char * w_row, const int k0, const int lh) {
    const int sb  = k0 / QK_K;
    const int sub = (k0 / ACT_DP2A_TK) & 1;
    const char * blk = w_row + sb * (int) sizeof(block_q4_K);
    const uint32_t * hp = (const uint32_t *) blk;
    r.dm    = __ldg(hp + 0);
    r.sc[0] = __ldg(hp + 1);
    r.sc[1] = __ldg(hp + 2);
    r.sc[2] = __ldg(hp + 3);
    const int j64 = sub * 2 + lh;
    const uint32_t * qp = (const uint32_t *) (blk + 16 + j64 * 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        r.q[i] = __ldg(qp + i);
    }
}

static __device__ __forceinline__ void alex_c_t_dp2a_store_q4_k(const act_dp2a_q4_k_reg & r,
        const int k0, const int lh, const int lr,
        int (*w_qs)[ACT_DP2A_TK/4 + 1], float (*w_d)[ACT_DP2A_KB], float (*w_m)[ACT_DP2A_KB]) {
    const int sub = (k0 / ACT_DP2A_TK) & 1;
    const int ib0 = sub * 4 + 2 * lh;
    const float d    = __half2float(__ushort_as_half((unsigned short) (r.dm & 0xFFFF)));
    const float dmin = __half2float(__ushort_as_half((unsigned short) (r.dm >> 16)));
    // Register-only scale/min unpack (zero stack frame):
    // sc[0] = bytes 0..3 (sc 0..3 low6), sc[1] = bytes 4..7 (m 0..3 low6), sc[2] = bytes 8..11 (sc/m 4..7 low4)
    auto unpack_sm = [&](int ib, uint32_t & sc_out, uint32_t & m_out) {
        if (ib < 4) {
            sc_out = (r.sc[0] >> (8 * ib)) & 63u;
            m_out  = (r.sc[1] >> (8 * ib)) & 63u;
        } else {
            const int k = ib - 4;
            const uint32_t b8 = (r.sc[2] >> (8 * k)) & 0xFFu;
            const uint32_t b0 = (r.sc[0] >> (8 * k)) & 0xFFu;
            const uint32_t b4 = (r.sc[1] >> (8 * k)) & 0xFFu;
            sc_out = (b8 & 0xFu) | ((b0 >> 6) << 4);
            m_out  = (b8 >> 4)   | ((b4 >> 6) << 4);
        }
    };
    uint32_t sc0, m0, sc1, m1;
    unpack_sm(ib0 + 0, sc0, m0);
    unpack_sm(ib0 + 1, sc1, m1);
    w_d[lr][2*lh + 0] = d * (float) sc0;
    w_m[lr][2*lh + 0] = dmin * (float) m0;
    w_d[lr][2*lh + 1] = d * (float) sc1;
    w_m[lr][2*lh + 1] = dmin * (float) m1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t q = r.q[j];
        w_qs[lr][2*lh*8 + 0 + j] = (int) (q & 0x0F0F0F0Fu);
        w_qs[lr][2*lh*8 + 8 + j] = (int) ((q >> 4) & 0x0F0F0F0Fu);
    }
}

// ---- Unified 128x64 occupancy-2 DP2A kernel for Q8_0 (W8A16), Q4_0, IQ4_XS, Q4_K (W4A16) ----
template <ggml_type type, bool prefetch>
static __global__ void __launch_bounds__(ACT_DP2A_THREADS, 2) alex_c_t_mul_mat_dp2a(
        const char * __restrict__ w, const int16_t * __restrict__ aq,
        const float * __restrict__ ad, const float * __restrict__ as,
        float * __restrict__ dst,
        const int M, const int N, const int K, const int nb01, const int ldd) {
    constexpr bool has_min = (type == GGML_TYPE_Q4_K);
    __shared__ int   w_qs[ACT_DP2A_TM][ACT_DP2A_TK/4 + 1];
    __shared__ float w_d [ACT_DP2A_TM][ACT_DP2A_KB];
    __shared__ float w_m [has_min ? ACT_DP2A_TM : 1][ACT_DP2A_KB];
    __shared__ int   a_qs[ACT_DP2A_TN][ACT_DP2A_TK/2 + 1];
    __shared__ float a_d [ACT_DP2A_TN][ACT_DP2A_KB];
    __shared__ float a_s [has_min ? ACT_DP2A_TN : 1][ACT_DP2A_KB];

    const int tid  = threadIdx.x;
    const int tr   = tid % WARP_SIZE;
    const int tc   = (tid / WARP_SIZE) * 8;
    const int row0 = blockIdx.x * ACT_DP2A_TM;
    const int col0 = blockIdx.y * ACT_DP2A_TN;
    const int nb_k = K / QK16_ALEX_C_T;

    const int lr = tid >> 1;
    const int lh = tid & 1;
    const int lc = tid >> 2;
    const int lb = tid & 3;
    const char  * w_row = w  + min(row0 + lr, M - 1) * nb01;
    const int     a_col = min(col0 + lc, N - 1);
    const int4  * a_row = (const int4 *) (aq + a_col * K) + 4*lb;
    const float * d_row = ad + a_col * nb_k + lb;
    const float * s_row = has_min ? (as + a_col * nb_k + lb) : nullptr;

    float acc[4][8] = {{0.0f}};

    // Stage-prefetch register state per weight type
    uint2               wst_q8[9];
    uint32_t            wst_q4[9];
    act_dp2a_iq4_xs_reg wst_iq4;
    act_dp2a_q4_k_reg   wst_q4k;

    if constexpr (prefetch) {
        if constexpr (type == GGML_TYPE_Q8_0) {
            alex_c_t_dp2a_fetch_w_q8_0(wst_q8, (const uint2 *) w_row, lh);
        } else if constexpr (type == GGML_TYPE_Q4_0) {
            alex_c_t_dp2a_fetch_w_q4_0(wst_q4, w_row, lh);
        } else if constexpr (type == GGML_TYPE_IQ4_XS) {
            alex_c_t_dp2a_fetch_w_iq4_xs(wst_iq4, w_row, 0, lh);
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            alex_c_t_dp2a_fetch_w_q4_k(wst_q4k, w_row, 0, lh);
        }
    }

    for (int k0 = 0; k0 < K; k0 += ACT_DP2A_TK) {
        const int kb0 = k0 / QK16_ALEX_C_T;
        if constexpr (!prefetch) {
            if constexpr (type == GGML_TYPE_Q8_0) {
                alex_c_t_dp2a_fetch_w_q8_0(wst_q8, (const uint2 *) (w_row + kb0 * (int) sizeof(block_q8_0)), lh);
            } else if constexpr (type == GGML_TYPE_Q4_0) {
                alex_c_t_dp2a_fetch_w_q4_0(wst_q4, w_row + kb0 * (int) sizeof(block_q4_0), lh);
            } else if constexpr (type == GGML_TYPE_IQ4_XS) {
                alex_c_t_dp2a_fetch_w_iq4_xs(wst_iq4, w_row, k0, lh);
            } else if constexpr (type == GGML_TYPE_Q4_K) {
                alex_c_t_dp2a_fetch_w_q4_k(wst_q4k, w_row, k0, lh);
            }
        }
        if constexpr (type == GGML_TYPE_Q8_0) {
            alex_c_t_dp2a_store_q8_0(wst_q8, lh, lr, w_qs, w_d);
        } else if constexpr (type == GGML_TYPE_Q4_0) {
            alex_c_t_dp2a_store_q4_0(wst_q4, lh, lr, w_qs, w_d);
        } else if constexpr (type == GGML_TYPE_IQ4_XS) {
            alex_c_t_dp2a_store_iq4_xs(wst_iq4, k0, lh, lr, w_qs, w_d);
        } else if constexpr (type == GGML_TYPE_Q4_K) {
            alex_c_t_dp2a_store_q4_k(wst_q4k, k0, lh, lr, w_qs, w_d, w_m);
        }
        alex_c_t_dp2a_load_a<has_min>(a_row + k0 / 8, d_row + kb0, has_min ? (s_row + kb0) : nullptr, lc, lb, a_qs, a_d, a_s);
        __syncthreads();

        if constexpr (prefetch) {
            const int kn  = min(k0 + ACT_DP2A_TK, K - ACT_DP2A_TK);
            const int kbn = kn / QK16_ALEX_C_T;
            if constexpr (type == GGML_TYPE_Q8_0) {
                alex_c_t_dp2a_fetch_w_q8_0(wst_q8, (const uint2 *) (w_row + kbn * (int) sizeof(block_q8_0)), lh);
            } else if constexpr (type == GGML_TYPE_Q4_0) {
                alex_c_t_dp2a_fetch_w_q4_0(wst_q4, w_row + kbn * (int) sizeof(block_q4_0), lh);
            } else if constexpr (type == GGML_TYPE_IQ4_XS) {
                alex_c_t_dp2a_fetch_w_iq4_xs(wst_iq4, w_row, kn, lh);
            } else if constexpr (type == GGML_TYPE_Q4_K) {
                alex_c_t_dp2a_fetch_w_q4_k(wst_q4k, w_row, kn, lh);
            }
        }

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
                const float mw = has_min ? w_m[tr + 32*i][b] : 0.0f;
#pragma unroll
                for (int jc = 0; jc < 8; ++jc) {
                    acc[i][jc] += dw * a_d[tc + jc][b] * (float) isum[i][jc];
                    if constexpr (has_min) {
                        acc[i][jc] -= mw * a_s[tc + jc][b];
                    }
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
        const char * mode = pascal_mmq_arithmetic_mode(n > 0 ? "dp2a" : "fp32");
        if (pascal_mmq_arithmetic_explicit()) {
            if (strcmp(mode, "dp2a") == 0 || strcmp(mode, "dp2a-w8a16") == 0) {
                return PASCAL_ON("0221", true) ? (n > 0 ? n : 1) : 0;
            }
            return 0;
        }
        if (strcmp(mode, "off") == 0) { return 0; }
        return PASCAL_ON("0221", n > 0) ? std::max(n, 1) : 0;
    }();
    return v;
}

static int alex_c_t_dp2a_w4a16_mode() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_DP2A_W4A16");
        const int    n = e ? atoi(e) : -1;
        const char * mode = pascal_mmq_arithmetic_mode(e && n > 0 ? "dp2a-w4a16" : "fp32");
        if (pascal_mmq_arithmetic_explicit()) {
            if (strcmp(mode, "off") == 0 || strcmp(mode, "dp2a-w8a16") == 0) { return 0; }
            if (strcmp(mode, "dp2a") == 0 || strcmp(mode, "dp2a-w4a16") == 0) {
                return PASCAL_ON("0232", true) ? (e && n > 0 ? n : 1) : 0;
            }
            return PASCAL_ON("0232", true) ? -1 : 0;
        }
        if (strcmp(mode, "off") == 0) { return 0; }
        if (e != nullptr) {
            return PASCAL_ON("0232", n > 0) ? n : 0;
        }
        // Default: follows GGML_CUDA_DP2A_PREFILL when explicitly enabled, and always activates for native F16 src1
        return PASCAL_ON("0232", true) ? -1 : 0;
    }();
    return v;
}

template <ggml_type type>
static void alex_c_t_launch_dp2a(const char * w, const int16_t * aq, const float * ad, const float * as,
        float * dst, int M, int N, int K, int nb01, int ldd, cudaStream_t stream) {
    const dim3 grid((M + ACT_DP2A_TM - 1) / ACT_DP2A_TM, (N + ACT_DP2A_TN - 1) / ACT_DP2A_TN, 1);
    if (alex_c_t_dp2a_prefetch()) {
        alex_c_t_mul_mat_dp2a<type, true><<<grid, ACT_DP2A_THREADS, 0, stream>>>(w, aq, ad, as, dst, M, N, K, nb01, ldd);
    } else {
        alex_c_t_mul_mat_dp2a<type, false><<<grid, ACT_DP2A_THREADS, 0, stream>>>(w, aq, ad, as, dst, M, N, K, nb01, ldd);
    }
}

bool ggml_cuda_alex_c_t_dp2a_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, src0, src1, dst);
    return false;
#else
    const bool is_w8 = src0->type == GGML_TYPE_Q8_0;
    const bool is_w4 = src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_IQ4_XS;
    if (!is_w8 && !is_w4) {
        return false;
    }
    const bool is_a16_native = src1->type == GGML_TYPE_F16;
    if (!is_a16_native && src1->type != GGML_TYPE_F32) {
        return false;
    }

    // Activation-aware DP2A/DP4A dispatch (0232):
    // - Native F16 activations (A16): route directly to DP2A whenever 0232 is active (N >= 16), never down-quantizing to A8.
    // - F32 activations: opt-in via GGML_CUDA_DP2A_PREFILL (W8A16 + W4A16) or GGML_CUDA_DP2A_W4A16 (W4A16).
    const int on_dp2a = alex_c_t_dp2a_min_batch();
    const int on_w4   = alex_c_t_dp2a_w4a16_mode();
    int64_t min_batch = 0;
    if (is_a16_native) {
        if (on_w4 == 0) {
            return false;
        }
        min_batch = on_w4 > 1 ? on_w4 : 16;
    } else if (is_w8) {
        if (on_dp2a <= 0) {
            return false;
        }
        min_batch = on_dp2a == 1 ? 64 : on_dp2a;
    } else {
        if (on_w4 == 0) {
            return false;
        }
        if (on_w4 > 0) {
            min_batch = on_w4 == 1 ? 64 : on_w4;
        } else if (on_dp2a > 0) {
            min_batch = on_dp2a == 1 ? 64 : on_dp2a;
        } else {
            return false;
        }
    }

    const int64_t M = src0->ne[1], K = src0->ne[0], N = src1->ne[1];
    const int64_t k_align = (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_IQ4_XS) ? QK_K : ACT_DP2A_TK;
    const size_t  s1_elem = is_a16_native ? sizeof(half) : sizeof(float);
    if (dst->type != GGML_TYPE_F32 ||
            N < min_batch || K % k_align != 0 || src1->ne[0] != K ||
            src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
            !ggml_is_contiguous(src0) || src1->nb[0] != s1_elem || dst->nb[0] != sizeof(float) ||
            M > INT32_MAX || N > INT32_MAX || K > INT32_MAX ||
            ggml_cuda_info().devices[ctx.device].cc < 610 || GGML_CUDA_CC_IS_AMD(ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }

    const int64_t nb01 = src0->nb[1];
    const int64_t ldd  = dst->nb[1] / sizeof(float);
    const int64_t w_align = (src0->type == GGML_TYPE_Q4_0) ? 4 : 8;
    if (M * nb01 >= INT32_MAX || N * K * (int64_t) sizeof(int16_t) >= INT32_MAX || N * ldd >= INT32_MAX ||
            nb01 % w_align != 0 || (uintptr_t) src0->data % w_align != 0) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int64_t n_blocks = N * (K / QK16_ALEX_C_T);
    const bool need_sum = src0->type == GGML_TYPE_Q4_K;
    ggml_cuda_pool_alloc<int16_t> q(ctx.pool(), N * K);
    ggml_cuda_pool_alloc<float>   d(ctx.pool(), n_blocks);
    ggml_cuda_pool_alloc<float>   s(ctx.pool(), need_sum ? n_blocks : 1);
    {
        const int64_t grid = (n_blocks * WARP_SIZE + 255) / 256;
        const int s11 = (int) (src1->nb[1] / s1_elem);
        if (is_a16_native) {
            if (need_sum) {
                alex_c_t_quantize_q16<half, true><<<grid, 256, 0, stream>>>((const half *) src1->data, q.get(), d.get(), s.get(), (int) K, s11, (int) n_blocks);
            } else {
                alex_c_t_quantize_q16<half, false><<<grid, 256, 0, stream>>>((const half *) src1->data, q.get(), d.get(), nullptr, (int) K, s11, (int) n_blocks);
            }
        } else {
            if (need_sum) {
                alex_c_t_quantize_q16<float, true><<<grid, 256, 0, stream>>>((const float *) src1->data, q.get(), d.get(), s.get(), (int) K, s11, (int) n_blocks);
            } else {
                alex_c_t_quantize_q16<float, false><<<grid, 256, 0, stream>>>((const float *) src1->data, q.get(), d.get(), nullptr, (int) K, s11, (int) n_blocks);
            }
        }
    }

    if (is_w8) {
        PASCAL_FIRED("0221");
        PASCAL_FIRED_MODE("mmq-arithmetic", "dp2a-w8a16");
    } else {
        PASCAL_FIRED("0232");
        PASCAL_FIRED_MODE("mmq-arithmetic", "dp2a-w4a16");
    }
    if (is_a16_native) {
        PASCAL_FIRED("0232");
    }

    switch (src0->type) {
        case GGML_TYPE_Q8_0:
            alex_c_t_launch_dp2a<GGML_TYPE_Q8_0>((const char *) src0->data, q.get(), d.get(), nullptr, (float *) dst->data, (int) M, (int) N, (int) K, (int) nb01, (int) ldd, stream);
            break;
        case GGML_TYPE_Q4_0:
            alex_c_t_launch_dp2a<GGML_TYPE_Q4_0>((const char *) src0->data, q.get(), d.get(), nullptr, (float *) dst->data, (int) M, (int) N, (int) K, (int) nb01, (int) ldd, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            alex_c_t_launch_dp2a<GGML_TYPE_IQ4_XS>((const char *) src0->data, q.get(), d.get(), nullptr, (float *) dst->data, (int) M, (int) N, (int) K, (int) nb01, (int) ldd, stream);
            break;
        case GGML_TYPE_Q4_K:
            alex_c_t_launch_dp2a<GGML_TYPE_Q4_K>((const char *) src0->data, q.get(), d.get(), s.get(), (float *) dst->data, (int) M, (int) N, (int) K, (int) nb01, (int) ldd, stream);
            break;
        default:
            return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
#endif
}
