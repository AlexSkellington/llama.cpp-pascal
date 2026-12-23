// Alex_C.T 0216: Q2_K prefill tile in integers (sm_61).
// A weight is d*sc*q - m*scm with q in [0, 3] and 4 bit sub-block values sc, scm per 16 weights. sc*q <= 45 fits int8 exactly, so 64 weights
// (one activation scale) take one DP4A chain; the minimums take scm (bytes) times the integer activation sums (int16) with DP2A. Two
// conversions to float per 64 weights instead of twelve or more.
// Tile, inside the stock Q2_K size: qs[I][65], then d[I], m[I] and four ints [4][I] with the scm of 64 weights each.
#ifdef ALEX_C_T_Q2_K_INT

// a: two int16, b: four uint8, of which .lo reads bytes 0 and 1 and .hi bytes 2 and 3
static __device__ __forceinline__ int Alex_C_T_dp2a_lo(const int a, const int b, const int c) {
    int r;
    asm("dp2a.lo.s32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ int Alex_C_T_dp2a_hi(const int a, const int b, const int c) {
    int r;
    asm("dp2a.hi.s32.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8> static __device__ __forceinline__ void Alex_C_T_load_tiles_q2_K(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q2_K, I);
    static_assert(txs.dm >= 6*I, "the scales do not fit");
    int   * x_qs = x_tile;
    float * x_d  = (float *) (x_qs + txs.qs);
    float * x_m  = x_d + I;
    int   * x_sm = (int *) (x_m + I);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR2_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }
        const block_q2_K * bxi = (const block_q2_K *) x + kbx0 + i*stride;

        const int x_ql_0 = get_int_b4(bxi->qs, kqsx); // blocks are 84 bytes, all fields 4 byte aligned
        // loaded by every thread, so that the loads of all rows overlap: loads behind a condition would wait for each other
        const half2 dh = bxi->dm;
        const float dm = kqsx % 2 ? __half2float(dh.y) * 0.0625f : __half2float(dh.x);
        const int sc4[2] = { get_int_b4(bxi->scales, 2*(kqsx/8)), get_int_b4(bxi->scales, 2*(kqsx/8) + 1) };
#pragma unroll
        for (int l = 0; l < QR2_K; ++l) {
            const int k  = (kqsx/8)*32 + l*8 + kqsx % 8;
            const int sc = (sc4[l/2] >> (8*(2*(l%2) + (kqsx%8)/4))) & 0x0F;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + k] = ((x_ql_0 >> (2*l)) & 0x03030303) * sc; // no carry between bytes
        }
        if (kqsx % 8 < 2) {
            x_sm[(2*(kqsx/8) + kqsx % 8)*I + i] = (sc4[kqsx % 2] >> 4) & 0x0F0F0F0F;
        } else if (kqsx < 4) {
            x_d[(kqsx - 2)*I + i] = dm; // x_d and x_m; the integer sums are stored times 16
        }
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8> static __device__ __forceinline__ void Alex_C_T_vec_dot_q2_K_q8_1(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q2_K, I);
    const int   * x_qs = x;
    const float * x_d  = (const float *) (x_qs + txs.qs);
    const float * x_m  = x_d + I;
    const int   * x_sm = (const int *) (x_m + I);
    const int   * y_qs = y + 4;
    constexpr int nk = MMQ_TILE_NE_K/2; // 64 values

#pragma unroll
    for (int k01 = 0; k01 < MMQ_TILE_NE_K; k01 += nk) {
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int * yj = &y[(j0 + threadIdx.y)*MMQ_TILE_Y_K];
            const float2 y_df = __half22float2(((const half2 *) yj)[0]);
            const float  y_d  = k01 == 0 ? y_df.x : y_df.y;
            int s0, s1; // activation sums of 4x16 values, times 16
            if (k01 == 0) {
                s0 = yj[1] & 0xFFF0FFF0;
                s1 = yj[2] & 0xFFF0FFF0;
            } else {
                s0 = yj[3] & 0xFFF0FFF0;
                s1 = ((yj[1] & 0x000F000F) << 12) | ((yj[2] & 0x000F000F) << 8) | ((yj[3] & 0x000F000F) << 4);
            }
#pragma unroll
            for (int i0 = 0; i0 < I; i0 += warp_size) {
                const int i = i0 + threadIdx.x;
                const int * v = &x_qs[i*(2*MMQ_TILE_NE_K + 1) + k00 + k01];
                const int * u = &y_qs[(j0 + threadIdx.y)*MMQ_TILE_Y_K + k01];
                int sumi_d = 0;
#pragma unroll
                for (int c = 0; c < nk; c += 8) { // short chains: the next DP4A of a chain has to wait for the last one
                    int s = 0;
#pragma unroll
                    for (int n = c; n < c + 8; ++n) {
                        s = ggml_cuda_dp4a(v[n], u[n], s);
                    }
                    sumi_d += s;
                }
                const int sm = x_sm[((k00 + k01)/nk)*I + i];
                const int sumi_m = Alex_C_T_dp2a_hi(s1, sm, Alex_C_T_dp2a_lo(s0, sm, 0));
                sum[j0/nwarps*I/warp_size + i0/warp_size] += y_d * (x_d[i]*(float) sumi_d - x_m[i]*(float) sumi_m);
            }
        }
    }
}

#endif // ALEX_C_T_Q2_K_INT
