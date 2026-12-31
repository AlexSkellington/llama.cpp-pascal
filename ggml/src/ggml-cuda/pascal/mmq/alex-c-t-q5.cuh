// Alex_C.T 0229: Q5_0 and Q5_1 DP4A prefill optimizations on SM 6.1.
// - Fast branchless __vcmpeq4 5th-bit sign-extension in Alex_C_T_load_tiles_q5_0 (-72 SASS ops/tile,
//   eliminating __vsub4 and 16 shift/mask/or ops per row).
// - Unlocks I = 128 for J = 24..80 (fallback=false) and I = 64 for J = 8..64 (fallback=true) on
//   both Q5_0 and Q5_1, with Alex_C_T_small_tiles (J = 64) and 0214 wave-aware tile width selection.

#ifndef PASCAL_BUILD_OFF_0229

template <ggml_type type, int J, bool fallback, ggml_prec prec_src1 = GGML_PREC_Q8, bool split_k = false>
static __device__ __forceinline__ void Alex_C_T_load_tiles_q5_0(
        const char * __restrict__ x, const char * __restrict__ x_gate, int * __restrict__ x_tile, const int kbx0, const int i_max, const int stride) {
    GGML_UNUSED(x_gate);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = ggml_cuda_mmq_get_nthreads(type, J, fallback, prec_src1) / warp_size;
    constexpr int I         = ggml_cuda_mmq_get_I(type, J, fallback, prec_src1);
    constexpr tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(GGML_TYPE_Q5_0, I);
    int   * x_qs = x_tile;
    float * x_df = (float *) (x_qs + txs.qs);

    constexpr int threads_per_row = MMQ_ITER_K / (4 * QR5_0);
    constexpr int nrows = warp_size / threads_per_row;
    const int txi  = warp_size > threads_per_row ? threadIdx.x % threads_per_row : threadIdx.x;
    const int kbx  = txi / QI5_0;
    const int kqsx = txi % QI5_0;

    constexpr int part = ggml_cuda_mmq_x_part<fallback, split_k>(I, nrows * nwarps);
#pragma unroll 1
    for (int ip = 0; ip < I; ip += part)
#pragma unroll
    for (int i0 = ip; i0 < ip + part; i0 += nrows * nwarps) {
        int i = i0 + (nrows == 1 ? threadIdx.y : threadIdx.y*nrows + threadIdx.x/threads_per_row);
        const int i_src = ggml_cuda_mmq_x_src_row<fallback>(i, i_max);
        const block_q5_0 * bxi = (const block_q5_0 *) x + kbx0 + i_src*stride + kbx;
        const int ql = get_int_b2(bxi->qs, kqsx);
        const int qh = get_int_b2(bxi->qh, 0) >> (4 * kqsx);

#ifdef GGML_CUDA_SM61
        if constexpr (!fallback && (J == 48 || J == 56 || J == 64 || J == 72 || J == 80)) {
            const int dst = i*(2*MMQ_TILE_NE_K + 1) + kbx*(2*QI5_0) + kqsx;
            const uint32_t sign0 = (ggml_cuda_mmq_q5_high_bytes(qh) ^ 0x01010101u)*0xf0u;
            x_qs[dst] = (ql & 0x0F0F0F0F) | int(sign0);
            const uint32_t sign1 = (ggml_cuda_mmq_q5_high_bytes(uint32_t(qh) >> 16) ^ 0x01010101u)*0xf0u;
            x_qs[dst + QI5_0] = ((ql >> 4) & 0x0F0F0F0F) | int(sign1);
            continue;
        }
#endif

        // If 5th bit == 0, sign-extend nibble with 0xF0 (q - 16); if 5th bit == 1, high nibble is 0x00 (q in [0..15]).
        const int h0  = ((qh & 0x00000003) << 7) | ((qh & 0x0000000C) << 21);
        const int h1  = ((qh >> 9) & 0x00000180) | ((qh << 5) & 0x01800000);
        const int qs0 = ((ql >> 0) & 0x0F0F0F0F) | (__vcmpeq4(h0, 0) & 0xF0F0F0F0);
        const int qs1 = ((ql >> 4) & 0x0F0F0F0F) | (__vcmpeq4(h1, 0) & 0xF0F0F0F0);

        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kbx*(2*QI5_0) + kqsx + 0]     = qs0;
        x_qs[i*(2*MMQ_TILE_NE_K + 1) + kbx*(2*QI5_0) + kqsx + QI5_0] = qs1;
    }

    constexpr int blocks_per_tile_x_row = MMQ_TILE_NE_K / QI5_0;
    constexpr int rows_per_warp = warp_size / blocks_per_tile_x_row;
    const int kbxd = threadIdx.x % blocks_per_tile_x_row;

#pragma unroll
    for (int i0 = 0; i0 < I; i0 += nwarps * rows_per_warp) {
        int i = i0 + threadIdx.y * rows_per_warp + threadIdx.x / blocks_per_tile_x_row;
        const int i_src = ggml_cuda_mmq_x_src_row<fallback>(i, i_max);
        const block_q5_0 * bxi = (const block_q5_0 *) x + kbx0 + i_src*stride + kbxd;
        x_df[i*(MMQ_TILE_NE_K/QI5_0) + i/QI5_0 + kbxd] = bxi->d;
    }
}

#endif // PASCAL_BUILD_OFF_0229
