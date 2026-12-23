// Alex_C.T 0212: Q3_K prefill tile with the 6 bit sub-block scale multiplied into the int8 weight on load.
// q is in [-4, 3] and the scale in [-32, 31], so -(q*scale) is always in [-128, 124]: exact in int8. The tile then has
// one float scale (-d) per 256 weights and runs the Q8_0 dot product.

// per byte: (x * m) mod 256, m in [0, 255]; the 16 bit lanes cannot carry (255*255 < 65536)
static __device__ __forceinline__ int Alex_C_T_mul_bytes(const int x, const int m) {
    const unsigned e = ( (unsigned) x       & 0x00FF00FFu) * (unsigned) m;
    const unsigned o = (((unsigned) x >> 8) & 0x00FF00FFu) * (unsigned) m;
    return (int) ((e & 0x00FF00FFu) | ((o & 0x00FF00FFu) << 8));
}

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8> static __device__ __forceinline__ void Alex_C_T_load_tiles_q3_K(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q8_0, I);
    int   * x_qs = x_tile;
    float * x_df = (float *) (x_qs + txs.qs);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR3_K);
    constexpr int nrows = warp_size / threads_per_row;
    const int kqsx = threadIdx.x % threads_per_row;
    const int half = kqsx / 8;        // which 128 weights
    const int hi   = (kqsx % 8) / 4;  // which 16 of each 32 weights

#pragma unroll 2
    for (int i0 = 0; i0 < I; i0 += nrows*nwarps) {
        int i = i0 + threadIdx.y*nrows + threadIdx.x/threads_per_row;
        if (fallback) {
            i = min(i, i_max);
        }
        const block_q3_K * bxi = (const block_q3_K *) x + kbx0 + i*stride;

        const int x_ql_0 = get_int_b2(bxi->qs,    kqsx);
        const int x_qh_0 = get_int_b2(bxi->hmask, kqsx % (QI3_K/2)) >> (4 * (kqsx / (QI3_K/2)));
        const int sc[2]  = { unpack_scales_q3_K(bxi->scales, 2*half), unpack_scales_q3_K(bxi->scales, 2*half + 1) };

#pragma unroll
        for (int l = 0; l < QR3_K; ++l) {
            const int k = half*32 + l*8 + kqsx % 8;
            const int x_ql_k =  (x_ql_0 >> (2*l))       & 0x03030303;
            const int x_qh_k = ((x_qh_0 >>    l)  << 2) & 0x04040404;
            const int x_qs_k = __vsub4(x_ql_k | x_qh_k, 0x04040404);
            const int sc_k   = sc[l/2] >> (8*(2*(l%2) + hi));
            x_qs[i*(2*MMQ_TILE_NE_K + 1) + k] = Alex_C_T_mul_bytes(x_qs_k, -sc_k & 0xFF);
        }
        if (kqsx < 2*MMQ_TILE_NE_K/QI8_0) {
            x_df[i*(2*MMQ_TILE_NE_K/QI8_0) + i/(QI8_0/2) + kqsx] = -(float) bxi->d;
        }
    }
}
