// Alex_C.T 0217: Q4_K, Q5_K and Q6_K prefill dot products in integers (sm_61, opt-in at build time with
// -DGGML_CUDA_ALEX_C_T_KQ_INT). Fragment of mmq.cuh, included after the stock dot products.
//
// The stock DP4A dot products convert every 32-value dot product, every sub-block scale and every activation sum to float
// (about 40 instructions per 64 weights on sm_61, of which 16 are DP4A; I2F runs at a quarter rate there). Here they stay
// integers as long as one activation scale lasts:
// - Q4_K, Q5_K: the activations of these two types are quantized with one scale per 64 values and integer sums per 32
//   (layout D2S4, see quantize.cu), as Q2_K's activations already are (one scale per 64). Per 64 weights the minimums
//   take one DP2A on the integer sums (m0*s0 + m1*s1) instead of two half-to-float conversions and two multiplies, and
//   one activation scale instead of two. The coarser activation scale changes the rounding.
// - Q6_K: the activation layout is unchanged (one scale per 32): same values, same float operations, same result bits.
// - All types: the DP4A sums and the sub-block scales become floats with one full-rate FADD each (no I2F, see below), the
//   scales once per row instead of once per row and column. Every sum stays below 2^22, every product below 2^24: exact.
// The tile loaders are the stock ones.

#if defined(GGML_CUDA_ALEX_C_T_KQ_INT) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 610
#define ALEX_C_T_KQ_INT_DEVICE

// a: two int16, b: four uint8; .lo multiplies with bytes 0 and 1, .hi with bytes 2 and 3
static __device__ __forceinline__ int Alex_C_T_kq_dp2a_lo(const int a, const int b, const int c) {
    int r;
    asm("dp2a.lo.s32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
static __device__ __forceinline__ int Alex_C_T_kq_dp2a_hi(const int a, const int b, const int c) {
    int r;
    asm("dp2a.hi.s32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Integers become floats without I2F (a quarter-rate instruction on sm_61): an integer x with |x| < 2^22 added to the bits
// of 1.5*2^23 gives the bits of the float 1.5*2^23 + x, so one full-rate FADD of -1.5*2^23 gives (float) x exactly.
#define ALEX_C_T_KQ_MAGIC 0x4B400000
static __device__ __forceinline__ float Alex_C_T_kq_to_float(const int magic_plus_x) {
    return __int_as_float(magic_plus_x) - 12582912.0f;
}

// Q4_K / Q5_K: 128 weights of row i (4 sub-blocks of 32) against 128 activations of column j (two scales, four sums)
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8> static __device__ __forceinline__ void Alex_C_T_vec_dot_q45_K_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr bool q5       = type == GGML_TYPE_Q5_K;
    constexpr int row_ints  = q5 ? QR5_K*MMQ_TILE_NE_K + 1 : MMQ_TILE_NE_K + 1;   // stock tile strides

    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(type, I);
    const int   * x_qs = (const int   *) x;
    const half2 * x_dm = (const half2 *) x_qs + txs.qs;
    const int   * x_sc = (const int   *) x_dm + txs.dm;
    const int   * y_qs = (const int   *) y + 4;

    // i outer, j inner: the 4 scales as floats, the 4 minimums and d, dmin are read once per row, and only one row's worth
    // is live at a time (a copy for every row of the thread spilled registers in the MMQ kernels)
#pragma unroll
    for (int i0 = 0; i0 < I; i0 += warp_size) {
        const int i  = i0 + threadIdx.x;
        const int sc = x_sc[i*(MMQ_TILE_NE_K/8) + i/8 + k00/32 + 0];
        const int mb = x_sc[i*(MMQ_TILE_NE_K/8) + i/8 + k00/32 + 2];
        float scf[4];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            scf[b] = Alex_C_T_kq_to_float(ALEX_C_T_KQ_MAGIC | ((sc >> (8*b)) & 0xFF));
        }
        const float2 dm = __half22float2(x_dm[i]);

#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;
            const int * yj = y + j*MMQ_TILE_Y_K;
            const float2 yd = __half22float2(*((const half2 *) yj));   // activation scales of values 0..63 and 64..127
            const int s01 = yj[1];                                     // integer sums of values 0..31 | 32..63
            const int s23 = yj[2];                                     //                         64..95 | 96..127
            float sumf_d = 0.0f;
            float sumf_m = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) {   // 64 weights per activation scale
                float a = 0.0f;
#pragma unroll
                for (int s = 0; s < 2; ++s) {   // sub-block of 32: |dot| <= 32*31*127 < 2^22
                    const int b = 2*h + s;
                    int dot = ALEX_C_T_KQ_MAGIC;
                    if constexpr (q5) {
                        const int * v = &x_qs[i*row_ints + k00 + 8*b];
                        const int * u = &y_qs[j*MMQ_TILE_Y_K + 8*b];
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            dot = ggml_cuda_dp4a(v[l], u[l], dot);
                        }
                    } else {
                        // stock Q4_K tile: two sub-blocks share 8 ints, low and high nibbles
                        const int * v = &x_qs[i*row_ints + k00/2 + 8*(b/2)];
                        const int * u = &y_qs[j*MMQ_TILE_Y_K + 8*b];
#pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            dot = ggml_cuda_dp4a((v[l] >> (4*(b % 2))) & 0x0F0F0F0F, u[l], dot);
                        }
                    }
                    a += scf[b] * Alex_C_T_kq_to_float(dot);   // exact: |a| < 2^24
                }
                // m0*s0 + m1*s1 in one DP2A: |result| <= 2*63*32*127 < 2^22
                const int ms = h == 0 ? Alex_C_T_kq_dp2a_lo(s01, mb, ALEX_C_T_KQ_MAGIC) : Alex_C_T_kq_dp2a_hi(s23, mb, ALEX_C_T_KQ_MAGIC);
                const float d8 = h == 0 ? yd.x : yd.y;
                sumf_d += d8 * a;
                sumf_m += d8 * Alex_C_T_kq_to_float(ms);
            }
            sum[j0/nwarps*I/warp_size + i0/warp_size] += dm.x*sumf_d - dm.y*sumf_m;
        }
    }
}

// Q6_K: same tile and activation layout as the stock code; the same float operations on the same exact values
template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8> static __device__ __forceinline__ void Alex_C_T_vec_dot_q6_K_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);

    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q6_K, I);
    const int   * x_qs = (const int   *) x;
    const float * x_df = (const float *) x_qs + txs.qs;
    const int   * x_sc = (const int   *) x_df + txs.dm;
    const int   * y_qs = (const int   *) y + 4;
    const float * y_df = (const float *) y;

#pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += QR6_K*VDR_Q6_K_Q8_1_MMQ) {
        const int k0 = k00 + k01;
#pragma unroll
        for (int i0 = 0; i0 < I; i0 += warp_size) {   // i outer: one row's scales live at a time
            const int i  = i0 + threadIdx.x;
            const int sc = x_sc[i*(MMQ_TILE_NE_K/8) + i/8 + k0/16];   // 4 int8 scales of these 64 weights
            float scf[4];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                scf[b] = Alex_C_T_kq_to_float(ALEX_C_T_KQ_MAGIC + ((sc << (24 - 8*b)) >> 24));
            }
            const float d6 = x_df[i*(MMQ_TILE_NE_K/QI6_K) + i/QI6_K];
#pragma unroll
            for (int j0 = 0; j0 < J; j0 += nwarps) {
                const int j = j0 + threadIdx.y;
                const float * d8 = &y_df[j*MMQ_TILE_Y_K + k01/QI8_1];
                const int * v = &x_qs[i*(QR6_K*MMQ_TILE_NE_K + 1) + k0];
                const int * u = &y_qs[j*MMQ_TILE_Y_K + k01];
                float sumf = 0.0f;
#pragma unroll
                for (int i1 = 0; i1 < VDR_Q6_K_Q8_1_MMQ; i1 += 4) {   // 32 values per activation scale
                    int d0 = ALEX_C_T_KQ_MAGIC;   // 16 values: |dot| <= 16*32*127 < 2^22
                    int d1 = ALEX_C_T_KQ_MAGIC;
#pragma unroll
                    for (int l = i1; l < i1 + 2; ++l) {
                        d0 = ggml_cuda_dp4a(v[2*l + 0], u[2*l + 0], d0);
                        d0 = ggml_cuda_dp4a(v[2*l + 1], u[2*l + 1], d0);
                        d1 = ggml_cuda_dp4a(v[2*l + 4], u[2*l + 4], d1);
                        d1 = ggml_cuda_dp4a(v[2*l + 5], u[2*l + 5], d1);
                    }
                    sumf += d8[i1/4] * (scf[i1/2 + 0]*Alex_C_T_kq_to_float(d0) + scf[i1/2 + 1]*Alex_C_T_kq_to_float(d1));
                }
                sum[j0/nwarps*I/warp_size + i0/warp_size] += d6 * sumf;
            }
        }
    }
}

#endif // GGML_CUDA_ALEX_C_T_KQ_INT && sm_61
