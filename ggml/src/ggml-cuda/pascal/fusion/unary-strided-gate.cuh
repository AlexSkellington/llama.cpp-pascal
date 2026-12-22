// strided gate: CONT(view) -> unary -> MUL in one launch.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml-cuda/unary.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// generic opt-in fusion (GGML_CUDA_FUSE_STRIDED_GATE=1): CONT(row-strided f32 view x) -> UNARY -> MUL in one launch.
// x is read in place (row r at r*x_row_stride); same float expressions as the unfused unary and mul kernels.
void ggml_cuda_op_cont_unary_mul(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const int64_t x_row_stride,
        ggml_tensor * unary_node, ggml_tensor * mul_node) {
    const ggml_tensor * other = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && other->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(other) && ggml_is_contiguous(mul_node));
    const int64_t k  = ggml_nelements(mul_node);
    const int64_t nc = x->ne[0];
    const float * xd = (const float *) x->data;
    const float * gd = (const float *) other->data;
    float * dd = (float *) mul_node->data;
    cudaStream_t stream = ctx.stream();
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:     unary_gated_cuda<op_silu>    (xd, gd, dd, k, nc, x_row_stride, nc, stream); break;
        case GGML_UNARY_OP_SIGMOID:  unary_gated_cuda<op_sigmoid> (xd, gd, dd, k, nc, x_row_stride, nc, stream); break;
        case GGML_UNARY_OP_SOFTPLUS: unary_gated_cuda<op_softplus>(xd, gd, dd, k, nc, x_row_stride, nc, stream); break;
        default: GGML_ABORT("unsupported unary op for fused cont+unary+mul");
    }
}

// local patch 0193 (sm_61, GGML_CUDA_LP0193=1 enables): the qwen4exp linear-attention gate chain in one kernel.
// ADD(alpha, ssm_dt) -> UNARY softplus -> MUL(ssm_a) [-> views -> UNARY sigmoid(beta)]: per element the same float
// expressions as kd_bin_small<op_add> (a + b), unary_gated_op_kernel<op_softplus> / unary_op_kernel (op_softplus,
// then * a) and unary_op_kernel<op_sigmoid>; the ADD and softplus results are intermediates (no other reader), as in
// the existing ADD + {UNARY, MUL} pair. Element (h, t): h < H (heads), t < T (tokens*seqs).
static __global__ void lp0193_gdn_gate_k(const float * alpha, const float * dt, const float * a, float * g_out,
        const float * beta, float * b_out, const int H, const int n, const int sa1, const int sb1) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int h = i % H;
    const int t = i / H;
    float x = alpha[t*sa1 + h];
    x = op_add_0193(x, dt[h]);
    g_out[i] = op_softplus(kd_opaque(x)) * a[h];
    if (b_out != nullptr) {
        b_out[i] = op_sigmoid(beta[t*sb1 + h]);
    }
}

void lp0193_gdn_gate(ggml_backend_cuda_context & ctx, const float * alpha, const float * dt, const float * a, float * g_out,
        const float * beta, float * b_out, int H, int n, int sa1, int sb1) {
    const int nb = (n + 255) / 256;
    lp0193_gdn_gate_k<<<nb, 256, 0, ctx.stream()>>>(alpha, dt, a, g_out, beta, b_out, H, n, sa1, sb1);
    CUDA_CHECK(cudaGetLastError());
}
