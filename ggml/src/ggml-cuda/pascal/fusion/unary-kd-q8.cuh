// kd-fuse: scale -> silu / swiglu writing the Q8_1 activation.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml-cuda/unary.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// local patch kd-fuse: scale -> silu (on the first n_lo values of each column) -> Q8_1 activation of the silu output.
// One block per column (one thread per padded value up to 1024); the scale value is x*scale + bias as in scale_f32, the silu value is op_silu of it, as the
// strided unary kernel computes from the stored scale output.
__launch_bounds__(1024, 1)
static __global__ void kd_scale_silu_q8_1(const float * __restrict__ x, float * sc, float * si, block_q8_1 * __restrict__ q,
        const int ne0, const int n_lo, const int64_t sx1, const int64_t ssc1, const int64_t ssi1, const int padded,
        const float scale, const float bias) {
    const int64_t t = blockIdx.x;
    for (int i = threadIdx.x; i < padded; i += blockDim.x) {
        float v = 0.0f;
        if (i < ne0) {
            v = scale * x[t*sx1 + i] + bias;
            sc[t*ssc1 + i] = v;
        }
        float s = 0.0f;
        if (i < n_lo) {
            s = op_silu(kd_opaque(v));
            si[t*ssi1 + i] = s;
        }
        kd_q8_1_one(kd_opaque(s), q, (t*padded + i)/QK8_1, i % QK8_1);
    }
}

void kd_scale_silu_q8_1_cuda(const float * x, float * sc, float * si, void * q, int ne0, int n_lo, int64_t sx1, int64_t ssc1,
        int64_t ssi1, int padded, int nt, float scale, float bias, cudaStream_t stream) {
    GGML_ASSERT(padded % QK8_1 == 0 && padded >= ne0 && padded >= n_lo);
    kd_scale_silu_q8_1<<<nt, std::min(padded, 1024), 0, stream>>>(x, sc, si, (block_q8_1 *) q, ne0, n_lo, sx1, ssc1, ssi1, padded, scale, bias);
    CUDA_CHECK(cudaGetLastError());
}

// local patch kd-fuse: swiglu (as unary_gated_op_kernel<op_silu>) -> Q8_1 activation of its output. One block per row, one thread per (padded) value up to 1024.
__launch_bounds__(1024, 1)
static __global__ void kd_swiglu_q8_1_k(const float * x, const float * g, float * dst, block_q8_1 * __restrict__ q,
        const int nc, const int64_t o0, const int64_t o1, const int padded) {
    const int64_t row = blockIdx.x;
    for (int i0 = threadIdx.x; i0 < padded; i0 += blockDim.x) {
        float v = 0.0f;
        if (i0 < nc) {
            v = op_silu(x[row*o0 + i0]) * g[row*o1 + i0];
            dst[row*nc + i0] = v;
        }
        kd_q8_1_one(kd_opaque(v), q, (row*padded + i0)/QK8_1, i0 % QK8_1);
    }
}

bool kd_swiglu_q8_1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, void * q, int64_t padded) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    if (ggml_get_glu_op(dst) != GGML_GLU_OP_SWIGLU || src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            (src1 && src1->type != GGML_TYPE_F32)) {
        return false;
    }
    if (!ggml_is_contiguous_1(src0) || src0->nb[0] != sizeof(float) || !ggml_is_contiguous(dst) ||
            (src1 && (!ggml_is_contiguous_1(src1) || src1->nb[0] != sizeof(float)))) {
        return false;
    }
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    const int64_t nrows = ggml_nrows(dst);
    if (dst->ne[0] != nc || ggml_nrows(src0) != nrows || (src1 && src1->ne[0] != nc) ||
            padded % QK8_1 != 0 || padded < nc || padded > INT32_MAX || nrows > INT32_MAX) {
        return false;
    }
    const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    const float * x = (const float *) src0->data;
    const float * g = src1 ? (const float *) src1->data : (const float *) src0->data;
    if (!src1) {
        x += swapped ? nc : 0;
        g += swapped ? 0 : nc;
    }
    const int64_t o0 = src0->nb[1] / sizeof(float);
    const int64_t o1 = src1 ? src1->nb[1] / sizeof(float) : src0->nb[1] / sizeof(float);
    kd_swiglu_q8_1_k<<<(unsigned) nrows, (unsigned) std::min<int64_t>(padded, 1024), 0, ctx.stream()>>>(x, g, (float *) dst->data, (block_q8_1 *) q, (int) nc, o0, o1, (int) padded);
    CUDA_CHECK(cudaGetLastError());
    return true;
}
