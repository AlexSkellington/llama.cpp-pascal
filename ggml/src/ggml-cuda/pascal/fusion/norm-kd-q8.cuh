// kd-fuse / KTP: RMS_NORM + MUL (+ Q8_1 activation) for the Pascal decode and prefill paths.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml-cuda/norm.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// local patch kd-fuse: RMS_NORM + MUL, the vectorised path of rms_norm_f32<float, 512, 1, true, do_multiply> for
// ncols = 2048 (same loads, same squares, same block_reduce, same scale and products), plus the Q8_1 activation of the
// product (8 lanes per 32-value block, flat layout).
template <int block_size>
__launch_bounds__(block_size, 1)
static __global__ void kd_rms_norm_mul_q8_1_k(const float * x, float * dst, const float * mul, block_q8_1 * __restrict__ q,
        const int ncols, const int64_t stride_row, const int64_t stride_channel, const int mul_nrows,
        const int64_t mul_stride_row, const float eps) {
    const int nrows   = gridDim.x;
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int tid     = threadIdx.x;

    extern __shared__ float s_sum[];

    const float * xc   = x + channel*stride_channel + row*stride_row;
    const int64_t orow = (int64_t) channel*nrows + row;
    float       * dstc = dst + orow*ncols;
    const float4 * mul4 = (const float4 *) (mul + (row % mul_nrows)*mul_stride_row);

    const int ncols4 = ncols / 4;
    float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    const int i = tid;
    if (i < ncols4) {
        xs = rms_norm_load4(xc, i);
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < ncols4) {
        r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = mul4[i];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        rms_norm_store4(dstc, i, r);
    }
    r.x = kd_opaque(r.x);
    r.y = kd_opaque(r.y);
    r.z = kd_opaque(r.z);
    r.w = kd_opaque(r.w);
    kd_q8_1_quad(r, q, orow*ncols + 4*i);
}

bool kd_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * rms, ggml_tensor * mul_node, void * q) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * m = mul_node->src[0] == rms ? mul_node->src[1] : mul_node->src[0];
    constexpr int block_size = 512;
    const int64_t ncols = x->ne[0];
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32) {
        return false;
    }
    if (ncols != 4*block_size || x->nb[0] != sizeof(float) || x->ne[3] != 1 || x->ne[2] > 65535 || x->ne[1] > INT32_MAX ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || ((uintptr_t) x->data) % 16 != 0) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) || !ggml_are_same_shape(mul_node, x) || ((uintptr_t) mul_node->data) % 16 != 0) {
        return false;
    }
    if (m->ne[0] != ncols || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(float) || x->ne[1] % m->ne[1] != 0 ||
            m->nb[1] % 16 != 0 || ((uintptr_t) m->data) % 16 != 0) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const dim3 blocks((unsigned) x->ne[1], (unsigned) x->ne[2], 1);
    kd_rms_norm_mul_q8_1_k<block_size><<<blocks, block_size, 32*sizeof(float), ctx.stream()>>>(
        (const float *) x->data, (float *) mul_node->data, (const float *) m->data, (block_q8_1 *) q, (int) ncols,
        x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), (int) m->ne[1], m->nb[1] / sizeof(float), eps);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// local patch 0190 (sm_61, GGML_CUDA_LP0190=1 enables): DSV4_HC_POST (identity comb, gated) + RMS_NORM + MUL + Q8_1 in
// one kernel. Block (row = stream, channel = token) owns the 2048 HC_POST outputs of its stream and token, which are
// exactly the values its RMS_NORM row reads, so no other block is involved. Each HC_POST element is computed with the
// expressions of kd_hc_post_f32 (dsv4-hc.cu) and stored; the norm, product and quantization below are a copy of
// kd_rms_norm_mul_q8_1_k with the loaded float4 replaced by the four just-computed (identical) floats.
template <int block_size>
__launch_bounds__(block_size, 1)
static __global__ void lp0190_hc_post_rms_norm_mul_q8_1_k(
        const float * bo, const float * res, const float * post, float * hcd,
        float * dst, const float * mul, block_q8_1 * __restrict__ q,
        const int ncols, const int sx1, const int sr1, const int sr2, const int sp0, const int sp1,
        const int64_t stride_row, const int64_t stride_channel, const int mul_nrows,
        const int64_t mul_stride_row, const float eps, const float gate_scale_in, const float gate_scale_out) {
    const int nrows   = gridDim.x;
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int tid     = threadIdx.x;

    extern __shared__ float s_sum[];

    // HC_POST: idst = row, it = channel (kd_hc_post_f32 with gated = true)
    float p = post[row*sp0 + channel*sp1];
    p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));

    float       * hcc  = hcd + channel*stride_channel + row*stride_row;
    const int64_t orow = (int64_t) channel*nrows + row;
    float       * dstc = dst + orow*ncols;
    const float4 * mul4 = (const float4 *) (mul + (row % mul_nrows)*mul_stride_row);

    const int ncols4 = ncols / 4;
    float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    const int i = tid;
    if (i < ncols4) {
        float v[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int i0 = 4*i + c;
            const float xv = bo[i0 + channel*sx1];
            float sum = xv * p;
            sum += res[i0 + row*sr1 + channel*sr2];
            v[c] = sum;
        }
        xs = make_float4(v[0], v[1], v[2], v[3]);
        rms_norm_store4(hcc, i, xs);
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < ncols4) {
        r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = mul4[i];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        rms_norm_store4(dstc, i, r);
    }
    r.x = kd_opaque(r.x);
    r.y = kd_opaque(r.y);
    r.z = kd_opaque(r.z);
    r.w = kd_opaque(r.w);
    kd_q8_1_quad(r, q, orow*ncols + 4*i);
}

static bool lp0190_fits_i32(int64_t v) {
    return v >= 0 && v <= INT32_MAX;
}

bool lp0190_hc_post_rms_norm_mul_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * hc, const ggml_tensor * post,
        float gate_in, float gate_out, ggml_tensor * rms, ggml_tensor * mul_node, void * q) {
    const ggml_tensor * bo  = hc->src[0];
    const ggml_tensor * res = hc->src[1];
    const ggml_tensor * x   = rms->src[0];
    const ggml_tensor * m   = mul_node->src[0] == rms ? mul_node->src[1] : mul_node->src[0];
    constexpr int block_size = 512;
    if (x != hc || hc->src[3] != nullptr || !bo || !res || !post) {
        return false;
    }
    if (bo->type != GGML_TYPE_F32 || res->type != GGML_TYPE_F32 || post->type != GGML_TYPE_F32 || hc->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t ncols = hc->ne[0];
    const int64_t hcn   = hc->ne[1];
    const int64_t nt    = hc->ne[2];
    // HC_POST shapes and unit element strides (kd_hc_post_f32 reads x [n_embd, nt], residual [n_embd, hc, nt], post [hc, nt])
    if (hc->ne[3] != 1 || bo->ne[0] != ncols || bo->ne[1] != nt || bo->ne[2] != 1 || bo->ne[3] != 1 ||
            !ggml_are_same_shape(res, hc) || post->ne[0] < hcn || post->ne[1] != nt || post->ne[2] != 1 || post->ne[3] != 1 ||
            bo->nb[0] != sizeof(float) || res->nb[0] != sizeof(float) || hc->nb[0] != sizeof(float)) {
        return false;
    }
    if (!lp0190_fits_i32((int64_t) (ggml_nbytes(bo)/sizeof(float))) || !lp0190_fits_i32((int64_t) (ggml_nbytes(res)/sizeof(float))) ||
            !lp0190_fits_i32((int64_t) (ggml_nbytes(post)/sizeof(float))) || !lp0190_fits_i32((int64_t) (ggml_nbytes(hc)/sizeof(float)))) {
        return false;
    }
    // the preconditions of kd_rms_norm_mul_q8_1 on x (= the HC_POST output), the MUL output and the weight
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32) {
        return false;
    }
    if (ncols != 4*block_size || x->nb[0] != sizeof(float) || x->ne[3] != 1 || x->ne[2] > 65535 || x->ne[1] > INT32_MAX ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || ((uintptr_t) x->data) % 16 != 0) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) || !ggml_are_same_shape(mul_node, x) || ((uintptr_t) mul_node->data) % 16 != 0) {
        return false;
    }
    if (m->ne[0] != ncols || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(float) || x->ne[1] % m->ne[1] != 0 ||
            m->nb[1] % 16 != 0 || ((uintptr_t) m->data) % 16 != 0) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const dim3 blocks((unsigned) x->ne[1], (unsigned) x->ne[2], 1);
    lp0190_hc_post_rms_norm_mul_q8_1_k<block_size><<<blocks, block_size, 32*sizeof(float), ctx.stream()>>>(
        (const float *) bo->data, (const float *) res->data, (const float *) post->data, (float *) hc->data,
        (float *) mul_node->data, (const float *) m->data, (block_q8_1 *) q, (int) ncols,
        (int) (bo->nb[1] / sizeof(float)), (int) (res->nb[1] / sizeof(float)), (int) (res->nb[2] / sizeof(float)),
        (int) (post->nb[0] / sizeof(float)), (int) (post->nb[1] / sizeof(float)),
        x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), (int) m->ne[1], m->nb[1] / sizeof(float), eps, gate_in, gate_out);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

// local patch kt-prefill r3 (sm_61): kd_rms_norm_mul_q8_1_k with the Q8_1 activation in the MMQ layout of
// quantize_mmq_q8_1 (one column per token, D4 or DS4 scales), for a consumer MUL_MAT that reads the MUL output as
// [ncols*nrows, ntokens]. Norm and products as kd_rms_norm_mul_q8_1_k; quantization as quantize_mmq_q8_1.
template <int block_size, mmq_q8_1_ds_layout ds_layout>
__launch_bounds__(block_size, 1)
static __global__ void ktp_rms_norm_mul_q8mmq_k(const float * x, float * dst, const float * mul, block_q8_1_mmq * __restrict__ q,
        const int ncols, const int64_t stride_row, const int64_t stride_channel, const int mul_nrows,
        const int64_t mul_stride_row, const float eps) {
    static_assert(ds_layout == MMQ_Q8_1_DS_LAYOUT_D4 || ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4, "layout");
    const int nrows   = gridDim.x;
    const int row     = blockIdx.x;
    const int channel = blockIdx.y;
    const int tid     = threadIdx.x;

    extern __shared__ float s_sum[];

    const float * xc   = x + channel*stride_channel + row*stride_row;
    const int64_t orow = (int64_t) channel*nrows + row;
    float       * dstc = dst + orow*ncols;
    const float4 * mul4 = (const float4 *) (mul + (row % mul_nrows)*mul_stride_row);

    const int ncols4 = ncols / 4;
    float4 xs = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float  tmp = 0.0f;
    const int i = tid;
    if (i < ncols4) {
        xs = rms_norm_load4(xc, i);
        tmp += xs.x*xs.x + xs.y*xs.y + xs.z*xs.z + xs.w*xs.w;
    }
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);
    const float scale = rsqrtf(tmp / ncols + eps);

    float4 r = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (i < ncols4) {
        r = make_float4(scale*xs.x, scale*xs.y, scale*xs.z, scale*xs.w);
        const float4 m = mul4[i];
        r.x *= m.x;
        r.y *= m.y;
        r.z *= m.z;
        r.w *= m.w;
        rms_norm_store4(dstc, i, r);
    }
    r.x = kd_opaque(r.x);
    r.y = kd_opaque(r.y);
    r.z = kd_opaque(r.z);
    r.w = kd_opaque(r.w);

    // quantize_mmq_q8_1: 8 lanes per 32 values, column = token, k = row*ncols + 4*i inside the column
    float amax = fabsf(r.x);
    amax = fmaxf(amax, fabsf(r.y));
    amax = fmaxf(amax, fabsf(r.z));
    amax = fmaxf(amax, fabsf(r.w));
#pragma unroll
    for (int offset = 4; offset > 0; offset >>= 1) {
        amax = fmaxf(amax, ggml_cuda_shfl_xor(amax, offset, WARP_SIZE));
    }
    const float d_inv = 127.0f / amax;
    char4 qv;
    qv.x = roundf(r.x*d_inv);
    qv.y = roundf(r.y*d_inv);
    qv.z = roundf(r.z*d_inv);
    qv.w = roundf(r.w*d_inv);
    const float d = 1.0f / d_inv;
    float sum = 0.0f;
    if (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        int sum_q = int(qv.x) + int(qv.y) + int(qv.z) + int(qv.w);
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            sum_q += ggml_cuda_shfl_xor(sum_q, offset, WARP_SIZE);
        }
        sum = d * float(sum_q);
    }
    if (i < ncols4) {
        const int64_t k   = (int64_t) row*ncols + 4*i;
        const int64_t ib  = (k / QK8_1_MMQ)*gridDim.y + channel;
        const int     iqs = (int) (k % QK8_1_MMQ);
        ((char4 *) q[ib].qs)[iqs/4] = qv;
        if (iqs % 32 == 0) {
            if (ds_layout == MMQ_Q8_1_DS_LAYOUT_DS4) {
                q[ib].ds4[iqs/32] = make_half2(d, sum);
            } else {
                q[ib].d4[iqs/32]  = d;
            }
        }
    }
}

bool ktp_rms_norm_mul_q8mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * rms, ggml_tensor * mul_node, void * q, int layout) {
    const ggml_tensor * x = rms->src[0];
    const ggml_tensor * m = mul_node->src[0] == rms ? mul_node->src[1] : mul_node->src[0];
    constexpr int block_size = 512;
    const int64_t ncols = x->ne[0];
    if (x->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul_node->type != GGML_TYPE_F32 || m->type != GGML_TYPE_F32) {
        return false;
    }
    if (ncols != 4*block_size || x->nb[0] != sizeof(float) || x->ne[3] != 1 || x->ne[2] > 65535 || x->ne[1] > 65535 ||
            x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || ((uintptr_t) x->data) % 16 != 0) {
        return false;
    }
    if (!ggml_is_contiguous(mul_node) || !ggml_are_same_shape(mul_node, x) || ((uintptr_t) mul_node->data) % 16 != 0) {
        return false;
    }
    if (m->ne[0] != ncols || m->ne[2] != 1 || m->ne[3] != 1 || m->nb[0] != sizeof(float) || x->ne[1] % m->ne[1] != 0 ||
            m->nb[1] % 16 != 0 || ((uintptr_t) m->data) % 16 != 0) {
        return false;
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    const dim3 blocks((unsigned) x->ne[1], (unsigned) x->ne[2], 1);
    if (layout == (int) MMQ_Q8_1_DS_LAYOUT_D4) {
        ktp_rms_norm_mul_q8mmq_k<block_size, MMQ_Q8_1_DS_LAYOUT_D4><<<blocks, block_size, 32*sizeof(float), ctx.stream()>>>(
            (const float *) x->data, (float *) mul_node->data, (const float *) m->data, (block_q8_1_mmq *) q, (int) ncols,
            x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), (int) m->ne[1], m->nb[1] / sizeof(float), eps);
    } else if (layout == (int) MMQ_Q8_1_DS_LAYOUT_DS4) {
        ktp_rms_norm_mul_q8mmq_k<block_size, MMQ_Q8_1_DS_LAYOUT_DS4><<<blocks, block_size, 32*sizeof(float), ctx.stream()>>>(
            (const float *) x->data, (float *) mul_node->data, (const float *) m->data, (block_q8_1_mmq *) q, (int) ncols,
            x->nb[1] / sizeof(float), x->nb[2] / sizeof(float), (int) m->ne[1], m->nb[1] / sizeof(float), eps);
    } else {
        return false;
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

