// Alex_C.T 0228: compact scale DP4A prefill tiles for IQ1_M, IQ2_XS, and IQ2_S on SM 6.1.
// - IQ1_M: stores 16 odd sub-block scales (2*ls+1 in [1..15]) as 8 planar uint16_t pairs + 1 float d,
//   combining each 16-weight DP4A pair (|s0|,|s1| <= 16*127*9 = 18288 <= 32767) via single-cycle DP2A,
//   unlocking I = 128 at J = 64..80 in 48 KB SMEM with zero 32-bit XMAD emulation and zero register spills.
// - IQ2_XS / IQ2_S: stores 16 sub-block scales as 8 planar half2s (32 B/row instead of 64 B/row),
//   unlocking I = 128 at J = 64..80 in 48 KB SMEM with bank-conflict-free planar loads and load-all-first tile loaders.

#ifndef PASCAL_BUILD_OFF_0228

static __device__ __forceinline__ int Alex_C_T_iq1m_dp2a_lo(const int a, const int b, const int c) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int r;
    asm("dp2a.lo.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
#else
    const int a0 = (int) (int16_t) (a & 0xFFFF);
    const int a1 = (int) (int16_t) (a >> 16);
    const int b0 = (int) (int8_t) (b & 0xFF);
    const int b1 = (int) (int8_t) ((b >> 8) & 0xFF);
    return c + a0 * b0 + a1 * b1;
#endif
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8>
static __device__ __forceinline__ void Alex_C_T_load_tiles_iq1_m(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ1_M, I);
    int      * x_qs = x_tile;
    float    * x_d  = (float    *) (x_qs + txs.qs);
    uint16_t * x_sc = (uint16_t *) (x_d + I);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR1_M);
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int nr    = I / (nrows * nwarps);
    const int kqsx = threadIdx.x % threads_per_row;

    int qs_p[nr];
    uint16_t qh_p[nr];
    uint32_t sc0_r[nr], sc1_r[nr];

#pragma unroll
    for (int r = 0; r < nr; ++r) {
        int i = (r*nwarps + threadIdx.y)*nrows + threadIdx.x/threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }
        const block_iq1_m * bxi = (const block_iq1_m *) x + kbx0 + i*stride;
        qs_p[r] = get_int_b4(bxi->qs, kqsx);
        qh_p[r] = ((const uint16_t *) bxi->qh)[kqsx];
    }
    if (kqsx == 0) {
#pragma unroll
        for (int r = 0; r < nr; ++r) {
            int i = (r*nwarps + threadIdx.y)*nrows + threadIdx.x/threads_per_row;
            if (fallback) {
                i = min(i, i_max);
            }
            const block_iq1_m * bxi = (const block_iq1_m *) x + kbx0 + i*stride;
            sc0_r[r] = (uint32_t) get_int_b4(bxi->scales, 0);
            sc1_r[r] = (uint32_t) get_int_b4(bxi->scales, 1);
        }
    }

#pragma unroll
    for (int r = 0; r < nr; ++r) {
        const int i = (r*nwarps + threadIdx.y)*nrows + threadIdx.x/threads_per_row;
        const int       qs_packed = qs_p[r];
        const uint8_t * qs        = (const uint8_t *) &qs_packed;
        const uint32_t  qh2       = qh_p[r];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const int qhl   = (int) (qh2 >> (4*l));
            const int grid  = iq1s_grid_gpu[qs[l] | ((qhl & 0x07) << 8)];
            const int grid0 = Alex_C_T_iq1_int8(grid & 0x0F0F0F0F, qhl & 0x08);
            const int grid1 = Alex_C_T_iq1_int8((grid >> 4) & 0x0F0F0F0F, qhl & 0x08);
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 0)] = grid0;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 1)] = grid1;
        }
    }
    if (kqsx == 0) {
#pragma unroll
        for (int r = 0; r < nr; ++r) {
            const int i = (r*nwarps + threadIdx.y)*nrows + threadIdx.x/threads_per_row;
            const uint32_t s0 = sc0_r[r] & 0xFFFFu;
            const uint32_t s1 = sc0_r[r] >> 16;
            const uint32_t s2 = sc1_r[r] & 0xFFFFu;
            const uint32_t s3 = sc1_r[r] >> 16;
            iq1m_scale_t scale;
            scale.u16 = (uint16_t) ((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
            x_d[i] = __half2float(scale.f16) * IQ1M_DELTA;
            x_sc[0 * I + i] = (uint16_t) ((((s0 >> 0) & 7u) << 1 | 1u) | ((((s0 >> 3) & 7u) << 1 | 1u) << 8));
            x_sc[1 * I + i] = (uint16_t) ((((s0 >> 6) & 7u) << 1 | 1u) | ((((s0 >> 9) & 7u) << 1 | 1u) << 8));
            x_sc[2 * I + i] = (uint16_t) ((((s1 >> 0) & 7u) << 1 | 1u) | ((((s1 >> 3) & 7u) << 1 | 1u) << 8));
            x_sc[3 * I + i] = (uint16_t) ((((s1 >> 6) & 7u) << 1 | 1u) | ((((s1 >> 9) & 7u) << 1 | 1u) << 8));
            x_sc[4 * I + i] = (uint16_t) ((((s2 >> 0) & 7u) << 1 | 1u) | ((((s2 >> 3) & 7u) << 1 | 1u) << 8));
            x_sc[5 * I + i] = (uint16_t) ((((s2 >> 6) & 7u) << 1 | 1u) | ((((s2 >> 9) & 7u) << 1 | 1u) << 8));
            x_sc[6 * I + i] = (uint16_t) ((((s3 >> 0) & 7u) << 1 | 1u) | ((((s3 >> 3) & 7u) << 1 | 1u) << 8));
            x_sc[7 * I + i] = (uint16_t) ((((s3 >> 6) & 7u) << 1 | 1u) | ((((s3 >> 9) & 7u) << 1 | 1u) << 8));
        }
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8>
static __device__ __forceinline__ void Alex_C_T_vec_dot_iq1_m_dp2a(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int ni        = I / warp_size;
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ1_M, I);

    const int      * x_qs = x;
    const float    * x_d  = (const float    *) (x_qs + txs.qs);
    const uint16_t * x_sc = (const uint16_t *) (x_d + I) + (k00 == 0 ? 0 : 4 * I);
    const int      * y_qs = y + 4;
    const float    * y_df = (const float    *) y;

#pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const uint16_t * x_scb = x_sc + b * I;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;
            const float yd = y_df[j*MMQ_TILE_Y_K + b];
            const int * yj = &y_qs[j*MMQ_TILE_Y_K + 8*b];
#pragma unroll
            for (int ii = 0; ii < ni; ++ii) {
                const int i = ii*warp_size + threadIdx.x;
                const int * xi = &x_qs[i*(2*MMQ_TILE_NE_K + 1) + k00 + 8*b];
                int s0 = 0;
                int s1 = 0;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s0 = ggml_cuda_dp4a(xi[n],     yj[n],     s0);
                    s1 = ggml_cuda_dp4a(xi[n + 4], yj[n + 4], s1);
                }
                const int s01  = __byte_perm(s0, s1, 0x5410);
                const int sumi = Alex_C_T_iq1m_dp2a_lo(s01, (int) x_scb[i], 0);
                sum[(j0/nwarps)*ni + ii] += (x_d[i] * yd) * (float) sumi;
            }
        }
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8>
static __device__ __forceinline__ void Alex_C_T_load_tiles_iq2_xs(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ2_XS, I);
    int   * x_qs = x_tile;
    half2 * x_df = (half2 *) (x_qs + txs.qs);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_XS)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int nr    = I / (nrows * nwarps);
    const int kqsx = threadIdx.x % threads_per_row;

    int q2_lo[nr], q2_hi[nr], ls_r[nr];
    ggml_half d_r[nr];

#pragma unroll
    for (int r = 0; r < nr; ++r) {
        int i = (r*nwarps + threadIdx.y)*nrows + threadIdx.x/threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }
        const block_iq2_xs * bxi = (const block_iq2_xs *) x + kbx0 + i*stride;
        q2_lo[r] = get_int_b2(bxi->qs, 2*kqsx + 0);
        q2_hi[r] = get_int_b2(bxi->qs, 2*kqsx + 1);
        ls_r[r]  = bxi->scales[kqsx];
        d_r[r]   = bxi->d;
    }

#pragma unroll
    for (int r = 0; r < nr; ++r) {
        const int i = (r*nwarps + threadIdx.y)*nrows + threadIdx.x/threads_per_row;
        const int2 q2_packed = make_int2(q2_lo[r], q2_hi[r]);
        const uint16_t * q2  = (const uint16_t *) &q2_packed;
#pragma unroll
        for (int l = 0; l < QR2_XS; ++l) {
            const uint2    grid_pos = ((const uint2 *) iq2xs_grid)[q2[l] & 0x1FF];
            const uint32_t signs    = unpack_ksigns(q2[l] >> 9);
            const int      signs0   = __vcmpne4(signs & 0x08040201, 0);
            const int      grid_l   = __vsub4(grid_pos.x ^ signs0, signs0);
            const int      signs1   = __vcmpne4(signs & 0x80402010, 0);
            const int      grid_h   = __vsub4(grid_pos.y ^ signs1, signs1);
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 0)] = grid_l;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 1)] = grid_h;
        }
        const float d  = __half2float(d_r[r]) * 0.125f;
        const int   ls = ls_r[r];
        x_df[kqsx * I + i] = __floats2half2_rn(d * (2*(ls & 0x0F) + 1), d * (2*(ls >> 4) + 1));
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8>
static __device__ __forceinline__ void Alex_C_T_load_tiles_iq2_s(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_IQ2_S, I);
    int   * x_qs = x_tile;
    half2 * x_df = (half2 *) (x_qs + txs.qs);

    constexpr int threads_per_row = (MMQ_ITER_K / (4 * QR2_S)) / 2;
    constexpr int nrows = warp_size / threads_per_row;
    constexpr int nr    = I / (nrows * nwarps);
    const int kqsx = threadIdx.x % threads_per_row;

    int qs_p[nr], sg_p[nr], qh_r[nr], ls_r[nr];
    ggml_half d_r[nr];

#pragma unroll
    for (int r = 0; r < nr; ++r) {
        int i = (r*nwarps + threadIdx.y)*nrows + threadIdx.x/threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }
        const block_iq2_s * bxi = (const block_iq2_s *) x + kbx0 + i*stride;
        qs_p[r] = get_int_b2(bxi->qs, kqsx);
        sg_p[r] = get_int_b2(bxi->qs, QK_K/32 + kqsx);
        qh_r[r] = bxi->qh[kqsx];
        ls_r[r] = bxi->scales[kqsx];
        d_r[r]  = bxi->d;
    }

#pragma unroll
    for (int r = 0; r < nr; ++r) {
        const int i = (r*nwarps + threadIdx.y)*nrows + threadIdx.x/threads_per_row;
        const int       qs_packed       = qs_p[r];
        const uint8_t * qs              = (const uint8_t *) &qs_packed;
        const int       qh              = qh_r[r];
        const int       signs_packed_32 = sg_p[r];
        const uint8_t * signs_packed_8  = (const uint8_t *) &signs_packed_32;
#pragma unroll
        for (int l = 0; l < QR2_S; ++l) {
            const int * grid_pos = (const int *) (iq2s_grid + (qs[l] | ((qh << (8 - 2*l)) & 0x300)));
            const int signs0 = __vcmpne4(((signs_packed_8[l] & 0x03) << 7) | ((signs_packed_8[l] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l] & 0x30) << 3) | ((signs_packed_8[l] & 0xC0) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 0)] = grid_l;
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + 8*kqsx + (2*l + 1)] = grid_h;
        }
        const float d  = __half2float(d_r[r]) * 0.125f;
        const int   ls = ls_r[r];
        x_df[kqsx * I + i] = __floats2half2_rn(d * (2*(ls & 0x0F) + 1), d * (2*(ls >> 4) + 1));
    }
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8>
static __device__ __forceinline__ void Alex_C_T_vec_dot_iq2_h2(
        const int * __restrict__ x, const int * __restrict__ y, float * __restrict__ sum, const int k00) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr int ni        = I / warp_size;
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(type, I);

    const int   * x_qs = x;
    const half2 * x_df = (const half2 *) (x_qs + txs.qs) + (k00 == 0 ? 0 : 4 * I);
    const int   * y_qs = y + 4;
    const float * y_df = (const float *) y;

#pragma unroll 1
    for (int b = 0; b < 4; ++b) {
        const half2 * x_dfb = x_df + b * I;
#pragma unroll
        for (int j0 = 0; j0 < J; j0 += nwarps) {
            const int j = j0 + threadIdx.y;
            const float yd = y_df[j*MMQ_TILE_Y_K + b];
            const int * yj = &y_qs[j*MMQ_TILE_Y_K + 8*b];
#pragma unroll
            for (int ii = 0; ii < ni; ++ii) {
                const int i = ii*warp_size + threadIdx.x;
                const int * xi = &x_qs[i*(2*MMQ_TILE_NE_K + 1) + k00 + 8*b];
                int s0 = 0;
                int s1 = 0;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s0 = ggml_cuda_dp4a(xi[n],     yj[n],     s0);
                    s1 = ggml_cuda_dp4a(xi[n + 4], yj[n + 4], s1);
                }
                const float2 df = __half22float2(x_dfb[i]);
                sum[(j0/nwarps)*ni + ii] += yd * (df.x * (float) s0 + df.y * (float) s1);
            }
        }
    }
}

#endif // PASCAL_BUILD_OFF_0228
