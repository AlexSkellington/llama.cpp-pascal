// 0158: IQ4_NL set_rows, one warp per block.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/set-rows.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// local patch 0158 kill switch: GGML_CUDA_LP0158=0 -> scalar k_set_rows_quant<block_iq4_nl>
static bool lp0158_enabled() {
    static const bool on = PASCAL_ON("0158", kd_env_on("GGML_CUDA_LP0158"));
    return on;
}

// local patch 0158: IQ4_NL set_rows, one warp per 32-value block (same index math as k_set_rows_quant).
template <typename src_t, typename idx_t>
static __global__ void lp0158_k_set_rows_iq4_nl(const src_t * __restrict__ src0,
                                                const idx_t * __restrict__ src1,
                                                block_iq4_nl * __restrict__ dst,
                                                const int64_t ne_total,
                                                const int64_t s01,
                                                const int64_t s02,
                                                const int64_t s03,
                                                const int64_t s10,
                                                const int64_t s11,
                                                const int64_t s12,
                                                const int64_t s1,
                                                const int64_t s2,
                                                const int64_t s3,
                                                const uint3   ne00,
                                                const uint3   ne01,
                                                const uint3   ne02,
                                                const uint3   ne11_fd,
                                                const uint3   ne12_fd) {
    __shared__ int8_t kv[16];
    if (threadIdx.x < 16) {
        kv[threadIdx.x] = kvalues_iq4nl[threadIdx.x];
    }
    __syncthreads();

    const int     lane = threadIdx.x % WARP_SIZE;
    const int64_t i    = (int64_t(blockDim.x) * blockIdx.x + threadIdx.x) / WARP_SIZE; // warp-uniform block index
    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * QK4_NL;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row    = src0 + i01*s01 + i02*s02 + i03*s03;
    block_iq4_nl * dst_row_ptr = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_iq4_nl);

    const float v = ggml_cuda_cast<float>(src0_row[i00 + lane]);
    lp0158_quantize_iq4_nl_warp(v, dst_row_ptr + i00 / QK4_NL, kv, lane);
}

template <typename src_t, typename idx_t>
static void lp0158_set_rows_cuda_iq4_nl(
        const src_t * src0_d, const idx_t * src1_d, block_iq4_nl * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne11, const int64_t ne12,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK4_NL == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / QK4_NL;
    if (ne_total <= 0 || ne00 <= 0 || ne01 <= 0 || ne02 <= 0 || ne11 <= 0 || ne12 <= 0) {
        return;
    }
    const int64_t warps_per_block = CUDA_SET_ROWS_BLOCK_SIZE / WARP_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size((unsigned) ((ne_total + warps_per_block - 1) / warps_per_block));

    lp0158_k_set_rows_iq4_nl<src_t, idx_t><<<grid_size, block_size, 0, stream>>>(
        src0_d, src1_d, dst_d, ne_total,
        nb01/sizeof(src_t), nb02/sizeof(src_t), nb03/sizeof(src_t),
        nb10/sizeof(idx_t), nb11/sizeof(idx_t), nb12/sizeof(idx_t),
        nb1, nb2, nb3,
        init_fastdiv_values((uint32_t) ne00), init_fastdiv_values((uint32_t) ne01), init_fastdiv_values((uint32_t) ne02),
        init_fastdiv_values((uint32_t) ne11), init_fastdiv_values((uint32_t) ne12));
}

// Warp-per-32-value-block Q8_0 set_rows, bit-identical to quantize_f32_q8_0_block.
template <typename src_t, typename idx_t>
static __global__ void lp0158_k_set_rows_q8_0(const src_t * __restrict__ src0,
                                              const idx_t * __restrict__ src1,
                                              block_q8_0 * __restrict__ dst,
                                              const int64_t ne_total,
                                              const int64_t s01,
                                              const int64_t s02,
                                              const int64_t s03,
                                              const int64_t s10,
                                              const int64_t s11,
                                              const int64_t s12,
                                              const int64_t s1,
                                              const int64_t s2,
                                              const int64_t s3,
                                              const uint3   ne00,
                                              const uint3   ne01,
                                              const uint3   ne02,
                                              const uint3   ne11_fd,
                                              const uint3   ne12_fd) {
    const int     lane = threadIdx.x % WARP_SIZE;
    const int64_t i    = (int64_t(blockDim.x) * blockIdx.x + threadIdx.x) / WARP_SIZE;
    if (i >= ne_total) {
        return;
    }

    const int64_t i_base = i * QK8_0;
    uint32_t      tmp    = (uint32_t) i_base;
    uint2         div_mod;

    div_mod           = fast_div_modulo(tmp, ne00);
    const int64_t i00 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne01);
    const int64_t i01 = div_mod.y;
    tmp               = div_mod.x;

    div_mod           = fast_div_modulo(tmp, ne02);
    const int64_t i02 = div_mod.y;
    const int64_t i03 = div_mod.x;

    const int64_t i12 = fastmodulo((uint32_t) i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t) i02, ne11_fd);
    const int64_t i10 = i01;

    ggml_cuda_pdl_sync();
    const int64_t dst_row = *(src1 + i10*s10 + i11*s11 + i12*s12);

    const src_t * src0_row  = src0 + i01*s01 + i02*s02 + i03*s03;
    block_q8_0 * dst_blk    = dst + (dst_row*s1 + i02*s2 + i03*s3) / sizeof(block_q8_0) + i00 / QK8_0;

    const float v = ggml_cuda_cast<float>(src0_row[i00 + lane]);
    float amax = fabsf(v);
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, offset));
    }
    const float d  = amax / ((1 << 7) - 1);
    const float id = d ? 1.0f / d : 0.0f;
    if (lane == 0) {
        dst_blk->d = d;
    }
    dst_blk->qs[lane] = roundf(v * id);
}

template <typename src_t, typename idx_t>
static void lp0158_set_rows_cuda_q8_0(
        const src_t * src0_d, const idx_t * src1_d, block_q8_0 * dst_d,
        const int64_t ne00, const int64_t ne01, const int64_t ne02, const int64_t ne03,
        const int64_t ne11, const int64_t ne12,
        const size_t nb01, const size_t nb02, const size_t nb03,
        const size_t nb10, const size_t nb11, const size_t nb12,
        const size_t nb1, const size_t nb2, const size_t nb3,
        cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK8_0 == 0);
    const int64_t ne_total = (ne00 * ne01 * ne02 * ne03) / QK8_0;
    if (ne_total <= 0 || ne00 <= 0 || ne01 <= 0 || ne02 <= 0 || ne11 <= 0 || ne12 <= 0) {
        return;
    }
    const int64_t warps_per_block = CUDA_SET_ROWS_BLOCK_SIZE / WARP_SIZE;
    const dim3 block_size(CUDA_SET_ROWS_BLOCK_SIZE);
    const dim3 grid_size((unsigned) ((ne_total + warps_per_block - 1) / warps_per_block));

    lp0158_k_set_rows_q8_0<src_t, idx_t><<<grid_size, block_size, 0, stream>>>(
        src0_d, src1_d, dst_d, ne_total,
        nb01/sizeof(src_t), nb02/sizeof(src_t), nb03/sizeof(src_t),
        nb10/sizeof(idx_t), nb11/sizeof(idx_t), nb12/sizeof(idx_t),
        nb1, nb2, nb3,
        init_fastdiv_values((uint32_t) ne00), init_fastdiv_values((uint32_t) ne01), init_fastdiv_values((uint32_t) ne02),
        init_fastdiv_values((uint32_t) ne11), init_fastdiv_values((uint32_t) ne12));
}

