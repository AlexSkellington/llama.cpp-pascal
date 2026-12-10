#include "common.cuh"
#include "dsv4-hc.cuh"
#include "kd-fuse.cuh" // local patch 0191


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}


// local patch kd-hc (Pascal sm_61, decode sizes): same per-element float expressions as dsv4_hc_pre_f32 / dsv4_hc_post_f32,
// with 32-bit index math; hc_post (identity comb) gives each thread one (i0, token) and all hc streams, so x and the
// token's index math are shared. Bit-identical (kd-bench + cmp). GGML_CUDA_KD_HC=0 disables.
template <bool gated>
static __global__ void kd_hc_pre_f32(
        const float * __restrict__ x, const float * __restrict__ weights, float * __restrict__ dst,
        const int n_embd, const int hc, const int nr,
        const int sx0, const int sx1, const int sx2, const int sw0, const int sw1, const int sw2, const int sd0, const int sd1,
        const float scale) {
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= nr) {
        return;
    }
    const int i0 = ir % n_embd;
    const int it = ir / n_embd;

    float sum = 0.0f;
    for (int ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

template <bool gated>
static __global__ void kd_hc_post_f32(
        const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post, float * __restrict__ dst,
        const int n_embd, const int hc, const int nr,
        const int sx0, const int sx1, const int sr0, const int sr1, const int sr2, const int sp0, const int sp1,
        const int sd0, const int sd1, const int sd2, const float gate_scale_in, const float gate_scale_out) {
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= nr) {
        return;
    }
    const int i0 = ir % n_embd;
    const int it = ir / n_embd;
    const float xv = x[i0*sx0 + it*sx1];
    for (int idst = 0; idst < hc; ++idst) {
        float p = post[idst*sp0 + it*sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        float sum = xv * p;
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
        dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
    }
}

static bool kd_hc_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_KD_HC"); return !(e && atoi(e) == 0); }();
    return on;
}

static bool kd_hc_fits(std::initializer_list<int64_t> v) {
    for (int64_t a : v) {
        if (a < 0 || a > (int64_t(1) << 30)) {
            return false;
        }
    }
    return true;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    if (ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DP4A && kd_hc_on() &&
            kd_hc_fits({nr, (int64_t) ggml_nelements(x), (int64_t) ggml_nelements(weights), (int64_t) ggml_nelements(dst),
                        (int64_t) (ggml_nbytes(x)/sizeof(float)), (int64_t) (ggml_nbytes(weights)/sizeof(float)), (int64_t) (ggml_nbytes(dst)/sizeof(float))})) {
        auto kkernel = gated ? kd_hc_pre_f32<true> : kd_hc_pre_f32<false>;
        kkernel<<<grid_dims, block_dims, 0, ctx.stream()>>>((const float *) x->data, (const float *) weights->data, (float *) dst->data,
            (int) n_embd, (int) hc, (int) nr,
            (int) (nbx0 / sizeof(float)), (int) (nbx1 / sizeof(float)), (int) (nbx2 / sizeof(float)),
            (int) (nbw0 / sizeof(float)), (int) (nbw1 / sizeof(float)), (int) (nbw2 / sizeof(float)),
            (int) (nbd0 / sizeof(float)), (int) (nbd1 / sizeof(float)), scale);
        return;
    }
    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

// local patch 0191 (sm_61, GGML_CUDA_LP0191=1 enables): kd_hc_pre_f32 (gated) that also writes the Q8_1 activation of its
// output in the flat MMVQ layout ([n_embd, nt], n_embd a multiple of MATRIX_ROW_PADDING, so padded == n_embd). The value
// is computed and stored exactly as in kd_hc_pre_f32; the quantization is kd_q8_1_one, the per-value math of
// quantize_q8_1 (one value per lane, 32 consecutive i0 of one token = one Q8_1 block, as quantize_q8_1 maps them).
static __global__ void lp0191_hc_pre_q8_f32(
        const float * __restrict__ x, const float * __restrict__ weights, float * __restrict__ dst, block_q8_1 * __restrict__ q,
        const int n_embd, const int hc, const int nr,
        const int sx0, const int sx1, const int sx2, const int sw0, const int sw1, const int sw2, const int sd0, const int sd1,
        const float scale) {
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= nr) {
        return; // nr is a multiple of 32: whole warps leave together, the warp reductions below see full warps
    }
    const int i0 = ir % n_embd;
    const int it = ir / n_embd;

    float sum = 0.0f;
    for (int ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        sum += xv * wv;
    }

    const float v = scale * sum;
    dst[i0*sd0 + it*sd1] = v;

    const int64_t i_cont = (int64_t) it*n_embd + i0;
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
    if (n_embd % MATRIX_ROW_PADDING != 0 || !ggml_is_contiguous(dst) || dst->ne[0] != n_embd || dst->ne[1] != n_tokens ||
            dst->ne[2] != 1 || dst->ne[3] != 1 || x->ne[3] != 1 ||
            !kd_hc_fits({nr, (int64_t) ggml_nelements(x), (int64_t) ggml_nelements(weights), (int64_t) ggml_nelements(dst),
                         (int64_t) (ggml_nbytes(x)/sizeof(float)), (int64_t) (ggml_nbytes(weights)/sizeof(float)),
                         (int64_t) (ggml_nbytes(dst)/sizeof(float))})) {
        return false;
    }
    const float scale = ggml_get_op_params_f32(dst, 0);
    const int block_size = 256;
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    lp0191_hc_pre_q8_f32<<<grid_dims, block_size, 0, ctx.stream()>>>((const float *) x->data, (const float *) weights->data,
        (float *) dst->data, (block_q8_1 *) q, (int) n_embd, (int) hc, (int) nr,
        (int) (x->nb[0] / sizeof(float)), (int) (x->nb[1] / sizeof(float)), (int) (x->nb[2] / sizeof(float)),
        (int) (weights->nb[0] / sizeof(float)), (int) (weights->nb[1] / sizeof(float)), (int) (weights->nb[2] / sizeof(float)),
        (int) (dst->nb[0] / sizeof(float)), (int) (dst->nb[1] / sizeof(float)), scale);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the [SCALE ->] SIGMOID -> SCALE chain
    const bool          gated = gate_scale_out != nullptr;
    const ggml_tensor * post  = gated
        ? (gate_scale_in != nullptr ? gate_scale_in->src[0] : gate_scale_out->src[0]->src[0])
        : dst->src[2];

    const float gate_in  = (gated && gate_scale_in != nullptr) ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    if (comb == nullptr && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DP4A && kd_hc_on() &&
            kd_hc_fits({nr, (int64_t) (ggml_nbytes(x)/sizeof(float)), (int64_t) (ggml_nbytes(residual)/sizeof(float)),
                        (int64_t) (ggml_nbytes(post)/sizeof(float)), (int64_t) (ggml_nbytes(dst)/sizeof(float))})) {
        const int nrk = (int) (n_embd * n_tokens);
        const dim3 kgrid((nrk + block_size - 1) / block_size, 1, 1);
        auto kkernel = gated ? kd_hc_post_f32<true> : kd_hc_post_f32<false>;
        kkernel<<<kgrid, block_dims, 0, ctx.stream()>>>((const float *) x->data, (const float *) residual->data,
            (const float *) post->data, (float *) dst->data, (int) n_embd, (int) hc, nrk,
            (int) (nbx0 / sizeof(float)), (int) (nbx1 / sizeof(float)),
            (int) (nbr0 / sizeof(float)), (int) (nbr1 / sizeof(float)), (int) (nbr2 / sizeof(float)),
            (int) (nbp0 / sizeof(float)), (int) (nbp1 / sizeof(float)),
            (int) (nbd0 / sizeof(float)), (int) (nbd1 / sizeof(float)), (int) (nbd2 / sizeof(float)),
            gate_in, gate_out);
        return;
    }
    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}
