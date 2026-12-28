// 0190: lifetimes of the inputs of fused kernels, also for a model that is split over several devices.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/fusion.cu, included after the matchers it uses.
//
// A fused kernel may not write over an input that it still reads. The allocator frees an input after its last node, so
// whether a kernel could be fused depended on where the output happened to land: on qwen4exp the expert sum was fused in 39
// of 40 layers, and a change elsewhere in the graph moved the odd one to another layer, with other rounding.
// ggml_cuda_fusion_add_alloc_deps prevents that, but only for one device: with tensor split the scheduler optimizes the
// graph of the meta backend, which calls ggml_backend_cuda_lp_alloc_deps below. It only adds lifetimes, the node order stays.

static bool lp0190_lifetimes_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0190"); return PASCAL_ON("0190", e == nullptr || atoi(e) != 0); }();
    return on;
}

// DSV4_HC_POST -> RMS_NORM -> MUL -> (views) -> MUL_MAT, see lp0190_fuse_hc_post_norm_q8: the blocks of the kernel share the
// block output row of a token, so neither the norm nor the matmul may lie on it. MMVQ batches only, the prompt graph and with it
// the compute buffer keep their size.
static void lp0190_hc_norm_alloc_deps(ggml_cgraph * g, int i, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * hc = g->nodes[i];
    if (hc->op != GGML_OP_DSV4_HC_POST || hc->ne[2] > 8 || i + 3 >= g->n_nodes) {
        return;
    }
    ggml_tensor * rms = g->nodes[i + 1];
    ggml_tensor * mul = g->nodes[i + 2];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != hc || mul->op != GGML_OP_MUL || (mul->src[0] != rms && mul->src[1] != rms)) {
        return;
    }
    int j = i + 3;
    while (j < g->n_nodes && ggml_cuda_is_view_or_noop(g->nodes[j])) {
        ++j;
    }
    if (j >= g->n_nodes || g->nodes[j]->op != GGML_OP_MUL_MAT) {
        return;
    }
    ggml_tensor * post = hc->src[2];   // the kernel computes the gate itself, from the raw weights
    while (post != nullptr && (post->op == GGML_OP_SCALE || post->op == GGML_OP_UNARY)) {
        post = post->src[0];
    }
    for (ggml_tensor * t : { hc->src[0], hc->src[1], post }) {
        if (t != nullptr) {
            params->add_alloc_dep(params->user_data, t, g->nodes[j]);
        }
    }
}

// weights * experts summed over the experts, see ggml_cuda_op_moe_weighted_reduction; returns the nodes to skip
static int lp0190_moe_sum_alloc_deps(ggml_cgraph * g, int i, ggml_backend_graph_optimize_params * params) {
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(g, i, match)) {
        return 0;
    }
    for (const ggml_tensor * t : { match.experts, match.weights, match.expert_scale }) {
        if (t != nullptr) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), match.dst);
        }
    }
    return match.node_count - 1;
}

void ggml_backend_cuda_lp_alloc_deps(ggml_cgraph * g, ggml_backend_graph_optimize_params * params) {
    if (!lp0190_lifetimes_on() || params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    for (int i = 0; i < g->n_nodes; ++i) {
        lp0190_hc_norm_alloc_deps(g, i, params);
        i += lp0190_moe_sum_alloc_deps(g, i, params);
    }
}
