// rope apply kernels matching the unfused rounding.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/rope.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
struct RopeApplyStrides {
    int64_t x[4];
    int64_t pe[4];
};

template<bool interleaved>
static __global__ void rope_apply_f32(
        const float * x, const float * pe, float * dst,
        int64_t half_dim, int64_t heads, int64_t tokens, int64_t pairs,
        RopeApplyStrides strides) {
    const int64_t index = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (index >= pairs) {
        return;
    }
    const int64_t j     = index % half_dim;
    const int64_t row   = index / half_dim;
    const int64_t token = row % tokens;
    const int64_t head  = (row / tokens) % heads;
    const int64_t batch = row / (tokens*heads);
    const int64_t i0    = interleaved ? 2*j : j;
    const int64_t i1    = interleaved ? 2*j + 1 : j + half_dim;
    const float * x_row = x + head*strides.x[1] + token*strides.x[2] + batch*strides.x[3];
    const float * matrix = pe + j*strides.pe[2] + token*strides.pe[3];
    const float a = x_row[i0*strides.x[0]];
    const float b = x_row[i1*strides.x[0]];
    const float c = matrix[0];
    const float s = matrix[strides.pe[1]];
    float * out = dst + row*half_dim*2;
    // Match the separate mul/add rounding of the unfused graph.
    if (interleaved) {
        out[i0] = __fadd_rn(__fmul_rn(a, c), __fmul_rn(b, matrix[strides.pe[0]]));
        out[i1] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, matrix[strides.pe[0] + strides.pe[1]]));
    } else {
        out[i0] = __fsub_rn(__fmul_rn(a, c), __fmul_rn(b, s));
        out[i1] = __fadd_rn(__fmul_rn(a, s), __fmul_rn(b, c));
    }
}

void ggml_cuda_op_rope_apply(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x  = dst->src[0];
    const ggml_tensor * pe = dst->src[1];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && pe->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));
    RopeApplyStrides strides;
    for (int i = 0; i < 4; ++i) {
        strides.x[i]  = x->nb[i]/sizeof(float);
        strides.pe[i] = pe->nb[i]/sizeof(float);
    }
    const int64_t pairs = ggml_nelements(x)/2;
    const dim3 blocks((pairs + CUDA_ROPE_BLOCK_SIZE - 1)/CUDA_ROPE_BLOCK_SIZE);
    const dim3 threads(CUDA_ROPE_BLOCK_SIZE);
    const ggml_cuda_kernel_launch_params launch_params = {blocks, threads, 0, ctx.stream()};
    if (ggml_get_op_params_i32(dst, 0)) {
        ggml_cuda_kernel_launch(rope_apply_f32<true>, launch_params,
            (const float *) x->data, (const float *) pe->data, (float *) dst->data,
            x->ne[0]/2, x->ne[1], x->ne[2], pairs, strides);
    } else {
        ggml_cuda_kernel_launch(rope_apply_f32<false>, launch_params,
            (const float *) x->data, (const float *) pe->data, (float *) dst->data,
            x->ne[0]/2, x->ne[1], x->ne[2], pairs, strides);
    }
}

