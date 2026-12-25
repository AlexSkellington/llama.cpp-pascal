// 0152 relative-position table.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml-cuda/inkling2.cu: included there before its use (it uses
// the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
// local patch 0152: PAD(W, rows +1) -> MUL_MAT(., R) -> SUB(., sinks) = the Inkling relative-position bias table
static __global__ void lp152_rel_table_f32(const float * W, const float * R, const float * S, float * dst,
        const int n_rel, const int n_ext, const int ne0, const int64_t w_s1, const int64_t r_s1, const int64_t r_s2,
        const int64_t s_s1, const int64_t s_s2, const int64_t d_s1, const int64_t d_s2) {
    const int e = blockIdx.x*blockDim.x + threadIdx.x;
    const int h = blockIdx.y;
    const int t = blockIdx.z;
    __shared__ float r[64];
    if (threadIdx.x < n_rel) {
        r[threadIdx.x] = R[h*r_s1 + t*r_s2 + threadIdx.x];
    }
    __syncthreads();
    if (e >= ne0) {
        return;
    }
    float acc = 0.0f;
    if (e < n_ext) {
        const float * w = W + e*w_s1;
        for (int k = 0; k < n_rel; ++k) {
            acc += w[k]*r[k];
        }
    }
    dst[e + h*d_s1 + t*d_s2] = acc - S[h*s_s1 + t*s_s2];
}

static int ggml_cuda_try_fuse_rel_table(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = PASCAL_ON("0152", kd_env_on("GGML_CUDA_LP152"));
    if (!on || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       sub = cgraph->nodes[i + 2];
    if (pad->op != GGML_OP_PAD || mm->op != GGML_OP_MUL_MAT || sub->op != GGML_OP_SUB || mm->src[0] != pad || sub->src[0] != mm) {
        return 0;
    }
    const int32_t * pp = (const int32_t *) pad->op_params;
    if (pp[0] != 0 || pp[1] != 0 || pp[2] != 0 || pp[3] != 1 || pp[4] != 0 || pp[5] != 0 || pp[6] != 0 || pp[7] != 0 || pp[8] != 0) {
        return 0;
    }
    const ggml_tensor * W = pad->src[0];
    const ggml_tensor * R = mm->src[1];
    const ggml_tensor * S = sub->src[1];
    for (const ggml_tensor * t : { W, R, S, (const ggml_tensor *) pad, mm, (const ggml_tensor *) sub }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    const int64_t n_rel = W->ne[0], n_ext = W->ne[1], H = R->ne[1], T = R->ne[2];
    if (n_rel < 1 || n_rel > 64 || W->ne[2] != 1 || W->ne[3] != 1 || R->ne[0] != n_rel || R->ne[3] != 1 ||
            mm->ne[0] != n_ext + 1 || mm->ne[1] != H || mm->ne[2] != T || !ggml_are_same_shape(mm, sub) ||
            S->ne[0] != 1 || S->ne[1] != H || S->ne[2] != T || S->ne[3] != 1 || H > 65535 || T > 65535) {
        return 0;
    }
    const ggml_op ops[3] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out, 1)) {
        return 0;
    }
    const int bs = 256;
    const dim3 grid((n_ext + 1 + bs - 1)/bs, H, T);
    PASCAL_FIRED("0152");
    lp152_rel_table_f32<<<grid, bs, 0, cuda_ctx->stream()>>>((const float *) W->data, (const float *) R->data, (const float *) S->data,
            (float *) sub->data, (int) n_rel, (int) n_ext, (int) (n_ext + 1), W->nb[1]/4, R->nb[1]/4, R->nb[2]/4,
            S->nb[1]/4, S->nb[2]/4, sub->nb[1]/4, sub->nb[2]/4);
    return 2;
}
