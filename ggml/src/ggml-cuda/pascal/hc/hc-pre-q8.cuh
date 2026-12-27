// 0191: HC_PRE also writes the Q8_1 activation of its MMVQ consumers.
// Alex_C.T Pascal fork, D5 category "hc". Fragment of ggml-cuda/dsv4-hc.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/hc.md.
// local patch 0191 (sm_61, on by default; GGML_CUDA_LP0191=0 disables): kd_hc_pre_f32 (gated) that also writes the Q8_1 activation of its
// output in the flat MMVQ layout ([n_embd, nt], n_embd a multiple of MATRIX_ROW_PADDING, so padded == n_embd). The value
// is computed and stored exactly as in kd_hc_pre_f32; the quantization is kd_q8_1_one, the per-value math of
// quantize_q8_1 (one value per lane, 32 consecutive i0 of one token = one Q8_1 block, as quantize_q8_1 maps them).
static __global__ void lp0191_hc_pre_q8_f32(
        const float * __restrict__ x, const float * __restrict__ weights, float * __restrict__ dst, block_q8_1 * __restrict__ q,
        const int n_embd, const int hc,
        const int sx0, const int sx1, const int sx2, const int sw0, const int sw1, const int sw2, const int sd0, const int sd1,
        const float scale) {
    // one row of blocks per token: no division, and no unrolling below (538 instructions before, fetched again at each launch)
    const int i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const int it = blockIdx.y;
    if (i0 >= n_embd) {
        return; // n_embd is a multiple of 32: whole warps leave together, the warp reductions below see full warps
    }

    float sum = 0.0f;
    #pragma unroll 1
    for (int ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        sum += xv * wv;
    }

    const float v = scale * sum;
    dst[i0*sd0 + it*sd1] = v;

    const uint32_t i_cont = it*n_embd + i0;
    kd_q8_1_one(kd_opaque(v), q, i_cont / QK8_1, (int) (i_cont % QK8_1));
}

bool lp0191_hc_pre_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];
    if (x->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            ggml_get_op_params_i32(dst, 1) == 0 || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_DP4A) {
        return false;
    }
    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    const int64_t nr       = n_embd * n_tokens;
    if (n_embd % MATRIX_ROW_PADDING != 0 || n_tokens > 65535 || !ggml_is_contiguous(dst) || dst->ne[0] != n_embd || dst->ne[1] != n_tokens ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || x->ne[3] != 1 ||
            !kd_hc_fits({nr, (int64_t) ggml_nelements(x), (int64_t) ggml_nelements(weights), (int64_t) ggml_nelements(dst),
                         (int64_t) (ggml_nbytes(x)/sizeof(float)), (int64_t) (ggml_nbytes(weights)/sizeof(float)),
                         (int64_t) (ggml_nbytes(dst)/sizeof(float))})) {
        return false;
    }
    const float scale = ggml_get_op_params_f32(dst, 0);
    const int block_size = 256;
    const dim3 grid_dims((n_embd + block_size - 1) / block_size, n_tokens, 1);
    lp0191_hc_pre_q8_f32<<<grid_dims, block_size, 0, ctx.stream()>>>((const float *) x->data, (const float *) weights->data,
        (float *) dst->data, (block_q8_1 *) q, (int) n_embd, (int) hc,
        (int) (x->nb[0] / sizeof(float)), (int) (x->nb[1] / sizeof(float)), (int) (x->nb[2] / sizeof(float)),
        (int) (weights->nb[0] / sizeof(float)), (int) (weights->nb[1] / sizeof(float)), (int) (weights->nb[2] / sizeof(float)),
        (int) (dst->nb[0] / sizeof(float)), (int) (dst->nb[1] / sizeof(float)), scale);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
