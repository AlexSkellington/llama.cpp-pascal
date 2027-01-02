// kd / KTP graph fusions, 0018 shared Q8_1 groups, 0190 / 0191 hc fusions, 0193 GDN gate, strided gate, view sum.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml-cuda/fusion.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
static bool ggml_cuda_should_fuse_glu_mmq(const ggml_tensor * glu, const ggml_tensor * dst, const int cc) {
    if (dst->op == GGML_OP_MUL_MAT_ID && glu->ne[1] == 1 && dst->src[2]->ne[0] > 1) {
        return false;
    }

    const ggml_tensor * weight = dst->src[0];
    const ggml_tensor * gate   = glu->src[0];
    const ggml_tensor * up     = glu->src[1] != nullptr ? glu->src[1] : gate;

    // native FP4 has its own activation quantization path
    const bool native_fp4 = blackwell_mma_available(cc) && (weight->type == GGML_TYPE_MXFP4 || weight->type == GGML_TYPE_NVFP4);

    // a padded weight buffer gets cleared on first use; the fused path must not skip that
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(weight) != ggml_backend_buffer_get_alloc_size(weight->buffer, weight) && weight->view_src;

    // the fused quantizer reads gate/up with float4 loads at the layout of the GLU output
    const bool layout_ok =
        gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        glu->ne[0] % 4 == 0 &&
        ggml_is_contiguous(glu) && ggml_is_contiguous(gate) && ggml_is_contiguous(up) &&
        ggml_cuda_is_aligned(gate, sizeof(float4)) && ggml_cuda_is_aligned(up, sizeof(float4));

    // only fuse where the plain dispatch would pick MMQ for this batch size
    const bool use_mmq = dst->op == GGML_OP_MUL_MAT ?
        !ggml_cuda_should_use_mmvq(weight->type, cc, glu->ne[1]) &&
            ggml_cuda_should_use_mmq(weight->type, cc, glu->ne[1], /*n_experts=*/0) :
        glu->ne[2] > get_mmvq_mmid_max_batch(weight->type, cc) &&
            ggml_cuda_should_use_mmq(weight->type, cc, glu->ne[2], weight->ne[2]);

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    return layout_ok && !native_fp4 && !bad_padding_clear && use_mmq &&
        std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) != valid_glu_ops.end();
}

// local patch 0018: one Q8_1 activation for every MMVQ consumer of the same input inside a graph segment.
thread_local std::unordered_set<const ggml_tensor *> lp0018_done; // nodes already computed early, this evaluation

bool lp0018_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data, b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// local patch 0148: single-column groups
static int lp0148_min_ncols() {
    static const int m = [] { const char * e = getenv("GGML_CUDA_LP0148_N1"); return (!e || atoi(e) != 0) ? 1 : 2; }();
    return m;
}

static bool lp0018_consumer_ok(const ggml_tensor * y, const ggml_tensor * x, int cc) {
    if (y->src[1] != x || !(y->flags & GGML_TENSOR_FLAG_COMPUTE) || ggml_get_src_scale(y, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * w = y->src[0];
    const int64_t ncols = y->op == GGML_OP_MUL_MAT_ID ? y->ne[2] : y->ne[1];
    if (!w || !w->buffer || !ggml_is_quantized(w->type) || y->type != GGML_TYPE_F32 || !ggml_is_contiguous(y) ||
            w->ne[0] != x->ne[0] || ncols < lp0148_min_ncols() || ncols > (y->op == GGML_OP_MUL_MAT_ID ? MMVQ_MOE_MAX_BATCH_SIZE : MMVQ_MAX_BATCH_SIZE) ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            ggml_cuda_op_mul_mat_use_fwht(y)) {
        return false;
    }
    if (y->op == GGML_OP_MUL_MAT) {
        return !y->src[2] && ggml_cuda_should_use_mmvq(w->type, cc, x->ne[1]);
    }
    if (y->op == GGML_OP_MUL_MAT_ID) {
        return y->src[2] && y->src[2]->type == GGML_TYPE_I32 && ncols <= get_mmvq_mmid_max_batch(w->type, cc);
    }
    return false;
}

// returns true when node i was computed (together with the other group members)
bool lp0018_try_group(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    if (ggml_cuda_info().devices[ctx->device].cc == GGML_CUDA_CC_DP4A &&
            !ggml_pascal_mode_on(ggml_pascal_fusion_matvec_mode())) {
        return false;
    }
    static const bool enabled = PASCAL_ON("0018", kd_env_on("GGML_CUDA_LP0018"));
    if (!enabled || !ctx->stream_context().concurrent_events.empty()) {
        return false;
    }
    ggml_tensor * a = graph->nodes[i];
    if (a->op != GGML_OP_MUL_MAT && a->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const ggml_tensor * x = a->src[1];
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !lp0018_consumer_ok(a, x, cc) ||
            lp0018_overlap(a, x) || lp0018_overlap(a, a->src[0]) || lp0018_overlap(a, a->src[2])) {
        return false;
    }
    constexpr int max_group = 8;
    ggml_tensor * group[max_group];
    int n = 0;
    group[n++] = a;
    if (a->op == GGML_OP_MUL_MAT_ID) {
        // MoE experts: only the adjacent pair with identical ids (v1 behaviour)
        if (i + 1 < graph->n_nodes) {
            ggml_tensor * b = graph->nodes[i + 1];
            if (b->op == GGML_OP_MUL_MAT_ID && b->src[2] == a->src[2] && lp0018_consumer_ok(b, x, cc) &&
                    !lp0018_overlap(b, x) && !lp0018_overlap(b, a) && !lp0018_overlap(b, b->src[0]) && !lp0018_overlap(b, b->src[2])) {
                group[n++] = b;
            }
        }
    } else {
        const int jmax = std::min(graph->n_nodes, i + 160);
        for (int j = i + 1; j < jmax && n < max_group; j++) {
            ggml_tensor * y = graph->nodes[j];
            if (!ggml_cuda_is_view_or_noop(y) && lp0018_overlap(y, x)) {
                break; // something rewrites the shared input: later readers see different data
            }
            if (y->op != GGML_OP_MUL_MAT || lp0018_done.count(y) || !lp0018_consumer_ok(y, x, cc)) {
                continue;
            }
            bool ok = !lp0018_overlap(y, x) && !lp0018_overlap(y, y->src[0]);
            for (int m = 0; ok && m < n; m++) {
                ok = !lp0018_overlap(y, group[m]);
            }
            for (int k = i; ok && k < j; k++) {
                const ggml_tensor * t = graph->nodes[k];
                if (lp0018_overlap(y, t)) {
                    ok = false;
                    break;
                }
                for (const ggml_tensor * s : t->src) {
                    if (s && lp0018_overlap(y, s)) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok) {
                group[n++] = y;
            }
        }
    }
    if (n < 2) {
        return false;
    }
    lp0018_mul_mat_vec_q_group(*ctx, group, n);
    for (int m = 0; m < n; m++) {
        lp0018_done.insert(group[m]);
    }
    PASCAL_FIRED("0018");
    if (ggml_cuda_info().devices[ctx->device].cc == GGML_CUDA_CC_DP4A) {
        PASCAL_FIRED_MODE("fusion-matvec", "auto");
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// local patch kd-fuse (2026-12-05, sm_61 only): decode fusions for Qwen4-35B-A3B, each bit-identical and with its own
// switch (default on): GGML_CUDA_KD_FUSE_SILU, GGML_CUDA_KD_FUSE_NORM, GGML_CUDA_KD_FUSE_SHEXP, GGML_CUDA_KD_FUSE_GLU.
// The producers write every output of the nodes they replace, so other readers of those tensors are unaffected; the
// matchers decline (and the unfused path runs) whenever a layout, an alias or the consumer's kernel choice differs.

// the consumer would run the plain MMVQ (no other kernel, no fusion) on x
static bool kd_prequant_ok(const ggml_tensor * y, const ggml_tensor * x, int cc) {
    if (!x || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || !lp0018_consumer_ok(y, x, cc)) {
        return false;
    }
    const ggml_tensor * w   = y->src[0];
    const ggml_tensor * ids = y->op == GGML_OP_MUL_MAT_ID ? y->src[2] : nullptr;
    if (ggml_cuda_should_use_mmq_few(w, x, ids, y, cc)) {
        return false;
    }
    if (y->op == GGML_OP_MUL_MAT) {
        const int ws = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        if (ggml_cuda_should_use_mmvf(w, x->type, y->type, cc, ws, x->ne[1], /*mul_mat_id =*/ false) ||
                ggml_cuda_should_use_mmf(w->type, cc, ws, w->ne, w->nb, x->ne[1], /*mul_mat_id =*/ false)) {
            return false;
        }
    } else if (y->ne[2] > MMVQ_MOE_MAX_BATCH_SIZE) {
        return false;
    }
    // the consumer's output must not alias anything it or the producer reads
    return !lp0018_overlap(y, x) && !lp0018_overlap(y, w) && !lp0018_overlap(y, ids);
}

static size_t kd_q8_1_bytes(const ggml_tensor * x, int64_t padded) {
    return (size_t) (x->ne[3]*x->ne[2]*x->ne[1]*padded) * sizeof(block_q8_1) / QK8_1;
}

// next node index >= j that is not a view / no-op, or -1 past jmax
static int kd_next_compute(const ggml_cgraph * g, int j, int jmax) {
    jmax = std::min(jmax, g->n_nodes);
    while (j < jmax && ggml_cuda_is_view_or_noop(g->nodes[j])) {
        ++j;
    }
    return j < jmax ? j : -1;
}

// a and b either do not overlap or are the very same elements (same base, same contiguous layout)
static bool kd_same_or_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    if (!lp0018_overlap(a, b)) {
        return true;
    }
    return a->data == b->data && ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_nbytes(a) == ggml_nbytes(b);
}

// 1. SCALE -> (views) -> UNARY silu on the first n_lo rows of the scale output -> (views) -> MUL_MAT (MMVQ)
static int kd_fuse_scale_silu(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, int cc) {
    ggml_tensor * sc = g->nodes[i];
    const ggml_tensor * x = sc->src[0];
    if (sc->op != GGML_OP_SCALE || x->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 ||
            x->nb[0] != sizeof(float) || sc->nb[0] != sizeof(float) || !ggml_are_same_shape(x, sc) ||
            sc->ne[2] != 1 || sc->ne[3] != 1 || sc->ne[1] < 1 || sc->ne[1] > MMVQ_MAX_BATCH_SIZE || sc->ne[0] > 4096) {
        return 0;
    }
    const int j = kd_next_compute(g, i + 1, i + 8);
    if (j < 0) {
        return 0;
    }
    ggml_tensor * si = g->nodes[j];
    if (si->op != GGML_OP_UNARY || ggml_get_unary_op(si) != GGML_UNARY_OP_SILU || si->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(si) || !(si->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return 0;
    }
    const ggml_tensor * v = si->src[0];
    if (v->data != sc->data || v->type != GGML_TYPE_F32 || v->nb[0] != sizeof(float) || v->nb[1] != sc->nb[1] ||
            v->ne[1] != sc->ne[1] || v->ne[2] != 1 || v->ne[3] != 1 || v->ne[0] > sc->ne[0]) {
        return 0;
    }
    const int k = kd_next_compute(g, j + 1, j + 8);
    if (k < 0) {
        return 0;
    }
    ggml_tensor * mm = g->nodes[k];
    if (mm->op != GGML_OP_MUL_MAT || !kd_prequant_ok(mm, si, cc)) {
        return 0;
    }
    const int64_t n_lo   = si->ne[0];
    const int64_t padded = GGML_PAD(n_lo, MATRIX_ROW_PADDING);
    if (padded < sc->ne[0] || !kd_same_or_disjoint(sc, x) || lp0018_overlap(si, sc) || lp0018_overlap(si, x) ||
            lp0018_overlap(mm, sc)) {
        return 0;
    }
    float scale, bias;
    memcpy(&scale, (const float *) sc->op_params + 0, sizeof(float));
    memcpy(&bias,  (const float *) sc->op_params + 1, sizeof(float));
    ggml_cuda_pool_alloc<char> q(ctx->pool(), kd_q8_1_bytes(si, padded));
    kd_scale_silu_q8_1_cuda((const float *) x->data, (float *) sc->data, (float *) si->data, q.get(), (int) sc->ne[0], (int) n_lo,
        x->nb[1] / sizeof(float), sc->nb[1] / sizeof(float), si->nb[1] / sizeof(float), (int) padded, (int) sc->ne[1],
        scale, bias, ctx->stream());
    kd_mul_mat_vec_q_prequant(*ctx, mm, q.get());
    return k - i;
}

static void * lp0191_hold(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i_prod);

// 2. RMS_NORM -> MUL (weight) -> (reshapes) -> MUL_MAT (MMVQ) reading the MUL output
static int kd_fuse_norm_q8(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, int cc) {
    ggml_tensor * rms = g->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM || i + 2 >= g->n_nodes ||
            !ggml_cuda_can_fuse(g, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return 0;
    }
    ggml_tensor * mul = g->nodes[i + 1];
    // the matmul that reads the product may come later: then the activation is held for it (0191)
    const auto hold = [&]() {
        const ggml_tensor * x = rms->src[0];
        const ggml_tensor * m = mul->src[0] == rms ? mul->src[1] : mul->src[0];
        void * q = kd_same_or_disjoint(mul, x) && !lp0018_overlap(mul, m) ? lp0191_hold(ctx, g, i + 1) : nullptr;
        if (!q) {
            return 0;
        }
        if (!kd_rms_norm_mul_q8_1(*ctx, rms, mul, q)) {
            lp0191_reset();
            return 0;
        }
        return 1;
    };
    const int j = kd_next_compute(g, i + 2, i + 10);
    if (j < 0) {
        return 0;
    }
    ggml_tensor * mm = g->nodes[j];
    if (mm->op != GGML_OP_MUL_MAT) {
        return hold();
    }
    const ggml_tensor * x  = mm->src[1];
    const ggml_tensor * xs = rms->src[0];
    const ggml_tensor * m  = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    if (!x || x->data != mul->data || ggml_nelements(x) != ggml_nelements(mul) || x->ne[0] % MATRIX_ROW_PADDING != 0 ||
            !kd_prequant_ok(mm, x, cc)) {
        return 0;
    }
    if (!kd_same_or_disjoint(mul, xs) || lp0018_overlap(mul, m) || lp0018_overlap(mm, mul) || lp0018_overlap(mm, xs) ||
            lp0018_overlap(mm, m)) {
        return 0;
    }
    ggml_cuda_pool_alloc<char> q(ctx->pool(), kd_q8_1_bytes(x, x->ne[0]));
    if (!kd_rms_norm_mul_q8_1(*ctx, rms, mul, q.get())) {
        return 0;
    }
    kd_mul_mat_vec_q_prequant(*ctx, mm, q.get());
    return j - i;
}

// 3. MUL_MAT (F32 [2048,1] gate weight, MMVF) -> UNARY sigmoid -> MUL (broadcast over rows) -> ADD
static int kd_fuse_shexp_tail(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, int cc) {
    ggml_tensor * mm = g->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || i + 3 >= g->n_nodes) {
        return 0;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * y = mm->src[1];
    if (w->type != GGML_TYPE_F32 || y->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 || mm->src[2] ||
            ggml_get_src_scale(mm, 0) != nullptr || ggml_cuda_op_mul_mat_use_fwht(mm) ||
            w->ne[0] != 2048 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
            y->ne[0] != 2048 || y->ne[1] < 1 || y->ne[1] > MMVQ_MAX_BATCH_SIZE || y->ne[2] != 1 || y->ne[3] != 1 || !ggml_is_contiguous(y) ||
            !ggml_is_contiguous(mm) || ((uintptr_t) w->data) % 8 != 0 || ((uintptr_t) y->data) % 8 != 0) {
        return 0;
    }
    const int ws = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (!ggml_cuda_should_use_mmvf(w, y->type, mm->type, cc, ws, y->ne[1], /*mul_mat_id =*/ false)) {
        return 0;
    }
    ggml_tensor * sig = g->nodes[i + 1];
    ggml_tensor * mul = g->nodes[i + 2];
    ggml_tensor * add = g->nodes[i + 3];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm ||
            sig->type != GGML_TYPE_F32 || !ggml_is_contiguous(sig)) {
        return 0;
    }
    if (mul->op != GGML_OP_MUL || mul->src[1] != sig || mul->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * sh = mul->src[0];
    const int64_t nt = y->ne[1];
    if (sh->type != GGML_TYPE_F32 || sh->ne[1] != nt || sh->ne[2] != 1 || sh->ne[3] != 1 || sh->nb[0] != sizeof(float) ||
            !ggml_are_same_shape(mul, sh) || !ggml_is_contiguous(mul)) {
        return 0;
    }
    if (add->op != GGML_OP_ADD || (add->src[0] != mul && add->src[1] != mul) || add->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(add, mul) || !ggml_is_contiguous(add)) {
        return 0;
    }
    const ggml_tensor * moe = add->src[0] == mul ? add->src[1] : add->src[0];
    if (moe == mul || moe->type != GGML_TYPE_F32 || !ggml_are_same_shape(moe, mul) || moe->nb[0] != sizeof(float)) {
        return 0;
    }
    for (int k = 1; k <= 3; ++k) {
        if (!(g->nodes[i + k]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    }
    // the dot inputs are read by every block while others write: no output may touch them; the elementwise operands
    // may only be shared element for element; the two tiny outputs touch nothing else. When only the ADD is read later
    // (inner), the kernel writes nothing else and the memory of the others does not matter.
    const int     idx[] = { i, i + 1, i + 2, i + 3 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    const bool    inner = ggml_can_fuse_subgraph_ext(g, idx, 4, ops, &idx[3], 1);
    for (const ggml_tensor * o : { (const ggml_tensor *) add, (const ggml_tensor *) mm, (const ggml_tensor *) sig, (const ggml_tensor *) mul }) {
        if (inner && o != add) {
            break;
        }
        if (lp0018_overlap(o, w) || lp0018_overlap(o, y)) {
            return 0;
        }
    }
    for (const ggml_tensor * o : { (const ggml_tensor *) mm, (const ggml_tensor *) sig }) {
        if (inner) {
            break;
        }
        if (lp0018_overlap(o, sh) || lp0018_overlap(o, moe) || lp0018_overlap(o, mul) || lp0018_overlap(o, add)) {
            return 0;
        }
    }
    if ((!inner && (lp0018_overlap(mm, sig) || !kd_same_or_disjoint(mul, sh) || !kd_same_or_disjoint(mul, moe) || !kd_same_or_disjoint(add, mul))) ||
            !kd_same_or_disjoint(add, sh) || !kd_same_or_disjoint(add, moe) ||
            !ggml_is_contiguous(sh) || !ggml_is_contiguous(moe)) {
        return 0;
    }
    if (!kd_shexp_tail(*ctx, mm, sig, mul, add, inner)) {
        return 0;
    }
    return 3;
}

// 4. GLU swiglu -> (a few nodes) -> MUL_MAT / MUL_MAT_ID (MMVQ) reading the GLU output; the consumer is computed early
static bool kd_fuse_glu_q8(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, int cc, std::vector<bool> & nodes_fused) {
    ggml_tensor * glu = g->nodes[i];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(glu)) {
        return false;
    }
    // the GLU output may only replace its inputs element for element (in-place allocation)
    for (const ggml_tensor * s : { glu->src[0], glu->src[1] }) {
        if (s && lp0018_overlap(glu, s) && !(glu->src[1] && kd_same_or_disjoint(glu, s))) {
            return false;
        }
    }
    const int j_end = std::min(i + 8, g->n_nodes);
    for (int j = i + 1; j < j_end; ++j) {
        ggml_tensor * dst = g->nodes[j];
        if (dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        if (dst->src[1] != glu) {
            continue;
        }
        if (nodes_fused[j] || lp0018_done.count(dst) || !kd_prequant_ok(dst, glu, cc)) {
            return false;
        }
        bool safe = true;
        for (int k = i + 1; k < j && safe; ++k) {
            const ggml_tensor * t = g->nodes[k];
            safe = !lp0018_overlap(dst, t);
            for (int s = 0; s < GGML_MAX_SRC && safe; ++s) {
                safe = t->src[s] == nullptr || !lp0018_overlap(dst, t->src[s]);
            }
            if (safe && !ggml_cuda_is_view_or_noop(t)) {
                // nothing in between may rewrite what the early consumer reads
                for (const ggml_tensor * s : { (const ggml_tensor *) glu, (const ggml_tensor *) dst->src[0], (const ggml_tensor *) dst->src[2] }) {
                    if (s && lp0018_overlap(t, s)) {
                        safe = false;
                    }
                }
            }
        }
        if (!safe) {
            return false;
        }
        const int64_t padded = GGML_PAD(glu->ne[0], MATRIX_ROW_PADDING);
        ggml_cuda_pool_alloc<char> q(ctx->pool(), kd_q8_1_bytes(glu, padded));
        if (!kd_swiglu_q8_1(*ctx, glu, q.get(), padded)) {
            return false;
        }
        kd_mul_mat_vec_q_prequant(*ctx, dst, q.get());
        nodes_fused[i] = true;
        nodes_fused[j] = true;
        return true;
    }
    return false;
}

static int kd_try_fuse(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, std::vector<bool> & nodes_fused) {
    static const bool on_silu  = PASCAL_ON("kd-fuse", kd_env_on("GGML_CUDA_KD_FUSE_SILU"));
    static const bool on_norm  = PASCAL_ON("kd-fuse", kd_env_on("GGML_CUDA_KD_FUSE_NORM"));
    static const bool on_shexp = PASCAL_ON("kd-fuse", kd_env_on("GGML_CUDA_KD_FUSE_SHEXP"));
    static const bool on_glu   = PASCAL_ON("kd-fuse", kd_env_on("GGML_CUDA_KD_FUSE_GLU"));
    if (!ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (cc != GGML_CUDA_CC_DP4A) {
        return 0;
    }
    const ggml_op op = g->nodes[i]->op;
    const bool norm = ggml_pascal_mode_on(ggml_pascal_fusion_normalize_mode());
    const bool matvec = ggml_pascal_mode_on(ggml_pascal_fusion_matvec_mode());
    if (norm && on_silu && op == GGML_OP_SCALE) {
        const int n = kd_fuse_scale_silu(ctx, g, i, cc);
        if (n > 0) {
            PASCAL_FIRED_MODE("fusion-normalize", "auto");
            PASCAL_FIRED("kd-fuse");
        }
        return n;
    }
    if (norm && on_norm && op == GGML_OP_RMS_NORM) {
        const int n = kd_fuse_norm_q8(ctx, g, i, cc);
        if (n > 0) {
            PASCAL_FIRED_MODE("fusion-normalize", "auto");
            PASCAL_FIRED("kd-fuse");
        }
        return n;
    }
    if (matvec && on_shexp && op == GGML_OP_MUL_MAT) {
        const int n = kd_fuse_shexp_tail(ctx, g, i, cc);
        if (n > 0) {
            PASCAL_FIRED_MODE("fusion-matvec", "auto");
            PASCAL_FIRED("kd-fuse");
        }
        return n;
    }
    if (matvec && on_glu && op == GGML_OP_GLU && kd_fuse_glu_q8(ctx, g, i, cc, nodes_fused)) {
        PASCAL_FIRED_MODE("fusion-matvec", "auto");
    }
    return 0;
}

// local patch 0190 (sm_61, decode; default on since 2026-12-20, GGML_CUDA_LP0190=0 = the old path):
// UNARY sigmoid -> SCALE -> DSV4_HC_POST (the qwen4exp hyper-connection combine, fused today as one kd_hc_post kernel)
// followed directly by the next mixer's RMS_NORM -> MUL -> (views) -> MUL_MAT (fused today by kd_fuse_norm_q8 into a
// norm+Q8_1 kernel plus the MMVQ). 0190 computes the HC_POST values inside the norm kernel: 3 launches -> 2, once after
// every attention and every FFN block (2 per layer). Each value goes through the same float expressions in the same
// order (see lp0190_hc_post_rms_norm_mul_q8_1_k); the HC_POST output is still written for its later readers.
static int lp0190_fuse_hc_post_norm_q8(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0190"); return PASCAL_ON("0190", e == nullptr || atoi(e) != 0); }();   // on since 12-20 (=0 off)
    if (!on || i + 5 >= g->n_nodes || g->nodes[i]->op != GGML_OP_UNARY || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (cc != GGML_CUDA_CC_DP4A ||
            !ggml_cuda_can_fuse(g, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        return 0;
    }
    ggml_tensor * sig = g->nodes[i];
    ggml_tensor * sc  = g->nodes[i + 1];
    ggml_tensor * hc  = g->nodes[i + 2];
    if (sc->src[0] != sig || hc->src[2] != sc || hc->src[3] != nullptr || ggml_get_op_params_f32(sc, 1) != 0.0f) {
        return 0;
    }
    // exactly the operands the existing fused call ggml_cuda_op_dsv4_hc_post(ctx, hc, nullptr, sc) uses
    const ggml_tensor * post     = sig->src[0];
    const float         gate_in  = 1.0f;
    const float         gate_out = ggml_get_op_params_f32(sc, 0);
    const ggml_tensor * bo  = hc->src[0];
    const ggml_tensor * res = hc->src[1];
    for (int k = 0; k < 3; ++k) {
        if (!(g->nodes[i + k]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    }

    // the norm part: the checks of kd_fuse_norm_q8 at i + 3
    const int ir = i + 3;
    ggml_tensor * rms = g->nodes[ir];
    if (rms->op != GGML_OP_RMS_NORM || rms->src[0] != hc || ir + 2 >= g->n_nodes ||
            !ggml_cuda_can_fuse(g, ir, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return 0;
    }
    ggml_tensor * mul = g->nodes[ir + 1];
    const int j = kd_next_compute(g, ir + 2, ir + 10);
    if (j < 0) {
        return 0;
    }
    ggml_tensor * mm = g->nodes[j];
    if (mm->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * x  = mm->src[1];
    const ggml_tensor * m  = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    if (!x || x->data != mul->data || ggml_nelements(x) != ggml_nelements(mul) || x->ne[0] % MATRIX_ROW_PADDING != 0 ||
            !kd_prequant_ok(mm, x, cc)) {
        return 0;
    }
    if (!kd_same_or_disjoint(mul, hc) || lp0018_overlap(mul, m) || lp0018_overlap(mm, mul) || lp0018_overlap(mm, hc) ||
            lp0018_overlap(mm, m)) {
        return 0;
    }
    // the HC_POST part: a block reads the block output row of its token (shared by the hc blocks of that token) and the
    // post weights, so nothing written may touch them; the residual and the outputs may only coincide element for element
    if (lp0018_overlap(hc, bo) || lp0018_overlap(hc, post) || !kd_same_or_disjoint(hc, res) || lp0018_overlap(hc, m) ||
            lp0018_overlap(mul, bo) || lp0018_overlap(mul, post) || !kd_same_or_disjoint(mul, res) ||
            lp0018_overlap(mm, bo) || lp0018_overlap(mm, res) || lp0018_overlap(mm, post)) {
        return 0;
    }
    ggml_cuda_pool_alloc<char> q(ctx->pool(), kd_q8_1_bytes(x, x->ne[0]));
    if (!lp0190_hc_post_rms_norm_mul_q8_1(*ctx, hc, post, gate_in, gate_out, rms, mul, q.get())) {
        return 0;
    }
    kd_mul_mat_vec_q_prequant(*ctx, mm, q.get());
    return j - i;
}

// local patch 0191 (sm_61, decode; default on since 2026-12-20, GGML_CUDA_LP0191=0 = the old path): the gated DSV4_HC_PRE
// (mixer output of qwen4exp, consumed by the attention / FFN matmuls) also writes the Q8_1 activation that its MMVQ
// consumers would each compute with a separate quantize_q8_1 launch; the consumers (lp0018 groups, the fused gate/up
// and shared-expert MMVQs, plain MMVQs) take it instead. One quantize launch less per mixer, 2 per layer.
// The activation stays valid until a node writes memory overlapping the HC_PRE output (checked node by node by the
// executor through lp0191_check) or the evaluation ends; only one activation is held at a time, so the pool sees
// strictly nested (LIFO) allocations.
struct lp0191_cache_t {
    std::unique_ptr<ggml_cuda_pool_alloc<char>> buf;
    const ggml_tensor * prod    = nullptr;
    const void *        data    = nullptr;
    int64_t             ne0     = 0;
    int64_t             n       = 0;
    int                 device  = -1;
    int                 i_prod  = -1;
    int                 checked = -1;
};
static thread_local lp0191_cache_t lp0191_cache;

void lp0191_reset() {
    lp0191_cache.buf.reset();
    lp0191_cache.prod = nullptr;
    lp0191_cache.data = nullptr;
}

const void * lp0191_cached_q8(const ggml_tensor * src1) {
    const lp0191_cache_t & c = lp0191_cache;
    // the tensor itself or a view of it (a reshape): a later tensor that merely reuses the memory never matches
    if (c.data == nullptr || src1 == nullptr || (src1 != c.prod && src1->view_src != c.prod) ||
            src1->data != c.data || src1->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(src1) || src1->ne[0] != c.ne0 || ggml_nelements(src1) != c.n ||
            c.device != ggml_cuda_get_device()) {
        return nullptr;
    }
    return c.buf->get();
}

void lp0191_check(const ggml_cgraph * g, int i) {
    lp0191_cache_t & c = lp0191_cache;
    if (c.data == nullptr) {
        return;
    }
    for (int k = std::max(c.checked + 1, 0); k <= i && k < g->n_nodes; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (k != c.i_prod && !ggml_cuda_is_view_or_noop(t) && lp0018_overlap(t, c.prod)) {
            lp0191_reset();
            return;
        }
    }
    c.checked = i;
}

// a buffer for the Q8_1 activation of prod = node i_prod, which the caller's kernel writes, when a matmul further down would
// quantize it (MMVQ batches); null when none does or another activation is still held
static void * lp0191_hold(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i_prod) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0191"); return PASCAL_ON("0191", e == nullptr || atoi(e) != 0); }();
    const ggml_tensor * prod = g->nodes[i_prod];
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    lp0191_cache_t & c = lp0191_cache;
    if (!on || cc != GGML_CUDA_CC_DP4A || !ggml_pascal_mode_on(ggml_pascal_hc_mode()) || c.data != nullptr || prod->view_src != nullptr || prod->ne[0] % MATRIX_ROW_PADDING != 0 ||
            !ggml_is_contiguous(prod) || !ctx->stream_context().concurrent_events.empty()) {
        return nullptr;
    }
    bool consumer = false;
    for (int j = i_prod + 1; j < std::min(g->n_nodes, i_prod + 160) && !consumer; ++j) {
        const ggml_tensor * y = g->nodes[j];
        const ggml_tensor * x = y->src[1];
        consumer = (y->op == GGML_OP_MUL_MAT || y->op == GGML_OP_MUL_MAT_ID) && x && (x == prod || x->view_src == prod) &&
            x->data == prod->data && x->ne[0] == prod->ne[0] && ggml_nelements(x) == ggml_nelements(prod) && kd_prequant_ok(y, x, cc);
        if (!consumer && !ggml_cuda_is_view_or_noop(y) && lp0018_overlap(y, prod)) {
            return nullptr;
        }
    }
    if (!consumer) {
        return nullptr;
    }
    c.n       = ggml_nelements(prod);
    c.buf     = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx->pool(), (size_t) c.n * sizeof(block_q8_1) / QK8_1);
    c.prod    = prod;
    c.data    = prod->data;
    c.ne0     = prod->ne[0];
    c.device  = ctx->device;
    c.i_prod  = i_prod;
    c.checked = i_prod;
    return c.buf->get();
}

// 0017 with the end of a mixture of experts with a shared expert in front: UNARY sigmoid (gate) -> MUL (shared expert) -> ADD (routed
// experts) -> ADD (residual) -> RMS_NORM -> MUL (weight), six nodes and up to five launches in one. The block output and the
// normed row stay materialised.
static int lp0017_fuse_shexp(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const ggml_op ops[] = { GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
    if (i + 6 > g->n_nodes || ggml_get_unary_op(g->nodes[i]) != GGML_UNARY_OP_SIGMOID) {
        return 0;
    }
    int idx[6];
    for (int k = 0; k < 6; ++k) {
        idx[k] = i + k;
        if (g->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }
    ggml_tensor ** n = g->nodes + i;
    const auto other = [](const ggml_tensor * t, const ggml_tensor * s) { return t->src[0] == s ? t->src[1] : (t->src[1] == s ? t->src[0] : nullptr); };
    const ggml_tensor * moe = other(n[2], n[1]);
    const ggml_tensor * res = other(n[3], n[2]);
    const int outs[] = { i + 3, i + 5 };
    if (n[1]->src[1] != n[0] || !moe || !res || !other(n[5], n[4]) || !ggml_can_fuse_subgraph_ext(g, idx, 6, ops, outs, 2)) {
        return 0;
    }
    void * q = lp0191_hold(ctx, g, i + 5);
    if (!lp0017_shexp_add_rms_norm_mul(*ctx, n[1]->src[0], n[0]->src[0], moe, res, n[3], n[4], n[5], q)) {
        if (q) {
            lp0191_reset();
        }
        return 0;
    }
    return 5;
}

static bool lp0191_fuse_hc_pre_q8(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, std::vector<bool> & nodes_fused) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0191"); return PASCAL_ON("0191", e == nullptr || atoi(e) != 0); }();   // on since 12-20 (=0 off)
    ggml_tensor * hp = g->nodes[i];
    if (!on || hp->op != GGML_OP_DSV4_HC_PRE || !ctx->stream_context().concurrent_events.empty() ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_DP4A || ggml_get_op_params_i32(hp, 1) == 0 ||
            !(hp->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    // only worth it when a matmul reads the output; the inputs must not alias the output (the kernel reads them while
    // other threads write)
    if (lp0018_overlap(hp, hp->src[0]) || lp0018_overlap(hp, hp->src[1])) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    bool consumer = false;
    for (int j = i + 1; j < std::min(g->n_nodes, i + 160) && !consumer; ++j) {
        const ggml_tensor * y = g->nodes[j];
        const ggml_tensor * x = y->src[1];
        consumer = (y->op == GGML_OP_MUL_MAT || y->op == GGML_OP_MUL_MAT_ID) && x && x->data == hp->data &&
            kd_prequant_ok(y, x, cc);
    }
    if (!consumer) {
        return false;
    }
    lp0191_reset(); // the previous activation (if any) is freed before the new one is taken: LIFO for the pool
    const int64_t n = ggml_nelements(hp);
    auto buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx->pool(), (size_t) n * sizeof(block_q8_1) / QK8_1);
    if (!lp0191_hc_pre_q8(*ctx, hp, buf->get())) {
        return false;
    }
    lp0191_cache_t & c = lp0191_cache;
    c.buf     = std::move(buf);
    c.prod    = hp;
    c.data    = hp->data;
    c.ne0     = hp->ne[0];
    c.n       = n;
    c.device  = ctx->device;
    c.i_prod  = i;
    c.checked = i;
    nodes_fused[i] = true; // computed here; the executor skips it
    return true;
}

// local patch 0193 (sm_61; GGML_CUDA_LP0193=1 enables, default off): qwen4exp linear-attention gate chain
//   ADD(alpha view, ssm_dt [H]) -> UNARY softplus -> MUL(ssm_a [H])   (today kd_bin_small + unary_gated, or 3 launches)
//   then, if the next compute node (only views between) is UNARY sigmoid of the beta view, that one as well
// in one launch. Returns the nodes to skip.
static bool lp0193_flat2(const ggml_tensor * t, int64_t H, int64_t T, int64_t & s1) {
    // t holds H contiguous floats per "row", T rows with one row stride (dims above 0 collapse)
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
        return false;
    }
    int64_t ne[4] = { t->ne[0], t->ne[1], t->ne[2], t->ne[3] };
    size_t  nb[4] = { t->nb[0], t->nb[1], t->nb[2], t->nb[3] };
    int d = 0;
    if (ne[0] == 1 && ne[1] == H && nb[1] == sizeof(float)) {
        d = 1; // [1, H, ...] (the beta view)
    } else if (ne[0] != H) {
        return false;
    }
    int64_t rows = 1;
    size_t  rs   = 0;
    for (int k = d + 1; k < 4; ++k) {
        if (ne[k] == 1) {
            continue;
        }
        if (rows == 1) {
            rs = nb[k];
        } else if (nb[k] != rs*rows) {
            return false;
        }
        rows *= ne[k];
    }
    if (rows != T || rs % sizeof(float) != 0 || rs/sizeof(float) > INT32_MAX) {
        return false;
    }
    s1 = rows == 1 ? H : (int64_t) (rs / sizeof(float));
    return true;
}

static int lp0193_fuse_gdn_gate(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0193"); return PASCAL_ON("0193", e != nullptr && atoi(e) != 0); }();
    ggml_tensor * add = g->nodes[i];
    if (!on || add->op != GGML_OP_ADD || i + 2 >= g->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_DP4A) {
        return 0;
    }
    ggml_tensor * sp  = g->nodes[i + 1];
    ggml_tensor * mul = g->nodes[i + 2];
    if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != add ||
            mul->op != GGML_OP_MUL || mul->src[0] != sp ||
            !ggml_can_fuse_subgraph(g, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { i + 2 })) {
        return 0;
    }
    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * dt    = add->src[1];
    const ggml_tensor * a     = mul->src[1];
    const int64_t H = add->ne[0];
    const int64_t T = ggml_nelements(add) / std::max<int64_t>(H, 1);
    int64_t sa1 = 0, sg1 = 0, tmp = 0;
    if (H <= 0 || H > 4096 || ggml_nelements(add) > (1 << 20) || add->type != GGML_TYPE_F32 || sp->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || !lp0193_flat2(alpha, H, T, sa1) ||
            dt->type != GGML_TYPE_F32 || ggml_nelements(dt) != H || !ggml_is_contiguous(dt) || dt->ne[0] != H ||
            a->type != GGML_TYPE_F32 || ggml_nelements(a) != H || !ggml_is_contiguous(a) || a->ne[0] != H ||
            !ggml_are_same_shape(mul, add) || !ggml_is_contiguous(mul) || !lp0193_flat2(mul, H, T, sg1) ||
            !ggml_are_same_shape(add, alpha)) {
        return 0;
    }
    (void) sg1;
    for (int k = 0; k < 3; ++k) {
        if (!(g->nodes[i + k]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
    }
    // outputs may not touch any input (the inputs are read by other threads while outputs are written)
    if (lp0018_overlap(mul, alpha) || lp0018_overlap(mul, dt) || lp0018_overlap(mul, a)) {
        return 0;
    }
    // optional: the sigmoid of the beta view right after (only views / no-ops in between)
    int j = kd_next_compute(g, i + 3, i + 8);
    ggml_tensor * sig  = nullptr;
    const ggml_tensor * beta = nullptr;
    int64_t sb1 = 0;
    if (j >= 0) {
        ggml_tensor * c = g->nodes[j];
        if (c->op == GGML_OP_UNARY && ggml_get_unary_op(c) == GGML_UNARY_OP_SIGMOID && c->type == GGML_TYPE_F32 &&
                (c->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_is_contiguous(c) && ggml_nelements(c) == H*T &&
                lp0193_flat2(c->src[0], H, T, sb1) && lp0193_flat2(c, H, T, tmp) && c->src[0] != mul && c->src[0] != add &&
                !lp0018_overlap(c, c->src[0]) && !lp0018_overlap(c, alpha) && !lp0018_overlap(c, dt) && !lp0018_overlap(c, a) &&
                !lp0018_overlap(c, mul) && !lp0018_overlap(mul, c->src[0])) {
            bool views_only = true;
            for (int k = i + 3; k < j && views_only; ++k) {
                views_only = ggml_cuda_is_view_or_noop(g->nodes[k]);
            }
            if (views_only) {
                sig  = c;
                beta = c->src[0];
            }
        }
    }
    PASCAL_FIRED("0193");
    lp0193_gdn_gate(*ctx, (const float *) alpha->data, (const float *) dt->data, (const float *) a->data, (float *) mul->data,
        beta ? (const float *) beta->data : nullptr, sig ? (float *) sig->data : nullptr, (int) H, (int) (H*T), (int) sa1, (int) sb1);
    return sig ? j - i : 2;
}

// local patch kt-prefill r3 (sm_61, GGML_CUDA_KTP_FUSE_NORM=0 disables): prefill form of kd_fuse_norm_q8.
// RMS_NORM -> MUL (weight) -> (views) -> MUL_MAT on the MMQ path at >= 128 columns: the norm kernel also writes the MMQ
// Q8_1 activation of the MUL output, the MUL_MAT then skips its own quantization. Values and order as unfused.
static int ktp_fuse_norm_q8mmq(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const bool on = PASCAL_ON("kt-prefill", kd_env_on("GGML_CUDA_KTP_FUSE_NORM"));
    ggml_tensor * rms = g->nodes[i];
    if (!on || rms->op != GGML_OP_RMS_NORM || i + 2 >= g->n_nodes || !ctx->stream_context().concurrent_events.empty() ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_DP4A ||
            !ggml_cuda_can_fuse(g, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return 0;
    }
    ggml_tensor * mul = g->nodes[i + 1];
    const int j = kd_next_compute(g, i + 2, i + 10);
    if (j < 0) {
        return 0;
    }
    ggml_tensor * mm = g->nodes[j];
    if (mm->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * x  = mm->src[1];
    const ggml_tensor * xs = rms->src[0];
    const ggml_tensor * m  = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    if (!x || x->data != mul->data || ggml_nelements(x) != ggml_nelements(mul) || !ggml_is_contiguous(mul) ||
            x->ne[1] != mul->ne[2] || x->ne[0] != mul->ne[0]*mul->ne[1] || mul->ne[3] != 1) {
        return 0;
    }
    const int layout = ktp_mmq_prequant_layout(*ctx, mm);
    if (layout < 0) {
        return 0;
    }
    if (!kd_same_or_disjoint(mul, xs) || lp0018_overlap(mul, m) || lp0018_overlap(mm, mul) || lp0018_overlap(mm, xs) ||
            lp0018_overlap(mm, m) || lp0018_overlap(mm, mm->src[0])) {
        return 0;
    }
    const bool done = ktp_mmq_run_prequant(*ctx, mm, [&](void * q) {
        return ktp_rms_norm_mul_q8mmq(*ctx, rms, mul, q, layout);
    });
    return done ? j - i : 0;
}

// local patch kt-prefill r3 (sm_61, GGML_CUDA_KTP_FUSE_HC=0 disables): MUL_MAT (Q6_K hc_up, MMQ, >= 128 columns)
// -> (views) -> DSV4_HC_PRE (gated, 4 streams) reading the MUL_MAT output: hc_pre runs in the MMQ write-back. The
// MUL_MAT output is still written when anything after hc_pre may read it.
static int ktp_fuse_hc_pre(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const bool on = PASCAL_ON("kt-prefill", kd_env_on("GGML_CUDA_KTP_FUSE_HC"));
    ggml_tensor * mm = g->nodes[i];
    if (!on || mm->op != GGML_OP_MUL_MAT || !mm->src[0] || mm->src[0]->type != GGML_TYPE_Q6_K ||
            !ctx->stream_context().concurrent_events.empty() || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_DP4A ||
            ktp_mmq_prequant_layout(*ctx, mm, /*padded_k =*/ false) < 0) {
        return 0;
    }
    const int k = kd_next_compute(g, i + 1, i + 8);
    if (k < 0) {
        return 0;
    }
    ggml_tensor * hc = g->nodes[k];
    if (hc->op != GGML_OP_DSV4_HC_PRE || ggml_get_op_params_i32(hc, 1) == 0 || !(hc->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return 0;
    }
    const ggml_tensor * xn = hc->src[0];
    const ggml_tensor * w  = hc->src[1];
    const int64_t n = xn ? xn->ne[0] : 0;
    if (!xn || !w || hc->src[2] || xn->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || hc->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(xn) || !ggml_is_contiguous(w) || !ggml_is_contiguous(hc) || !ggml_is_contiguous(mm) ||
            w->data != mm->data || xn->ne[1] != 4 || w->ne[0] != n || w->ne[1] != 4 || mm->ne[0] != 4*n ||
            xn->ne[2] != mm->ne[1] || w->ne[2] != mm->ne[1] || xn->ne[3] != 1 || w->ne[3] != 1 ||
            hc->ne[0] != n || hc->ne[1] != mm->ne[1] || hc->ne[2] != 1 || hc->ne[3] != 1 ||
            n % 16 != 0 || (4*n) % 128 != 0 || ggml_nelements(mm) > INT32_MAX) {
        return 0;
    }
    // the write-back reads xn and writes hc while mm's inputs are read: no aliasing between them
    if (lp0018_overlap(hc, xn) || lp0018_overlap(hc, mm) || lp0018_overlap(hc, mm->src[0]) || lp0018_overlap(hc, mm->src[1]) ||
            lp0018_overlap(mm, xn) || lp0018_overlap(mm, mm->src[1]) || lp0018_overlap(xn, mm->src[1]) ||
            lp0018_overlap(mm, mm->src[0])) {
        return 0;
    }
    // is the MUL_MAT output read by anything but hc (until its memory is rewritten)?
    bool write_gate = (mm->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
    for (int j = i + 1; j < g->n_nodes && !write_gate; ++j) {
        const ggml_tensor * t = g->nodes[j];
        if (j == k || ggml_cuda_is_view_or_noop(t)) {
            if (j != k && t->flags & GGML_TENSOR_FLAG_OUTPUT && lp0018_overlap(t, mm)) {
                write_gate = true;
            }
            continue;
        }
        for (const ggml_tensor * s : t->src) {
            if (s && lp0018_overlap(s, mm)) {
                write_gate = true;
                break;
            }
        }
        if (!write_gate && lp0018_overlap(t, mm)) {
            break; // rewritten: later readers see other data
        }
    }
    if (write_gate) {
        return 0; // measured: the fused write-back plus the gate write is slower than unfused (+1..8 %), keep the original
    }
    ktp_mmq_hc_pre(*ctx, mm, hc, false);
    return k - i;
}

// generic opt-in fusions (default off, any CUDA device). A row-uniform f32 tensor is read as rows of ne[0]
// contiguous floats spaced by one stride; returns that stride in floats, or -1.
static int64_t fuse_row_stride_f32(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
        return -1;
    }
    size_t s = 0;
    int64_t rows = 1;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] == 1) {
            continue;
        }
        if (s == 0) {
            s = t->nb[d];
        } else if (t->nb[d] != s*rows) {
            return -1;
        }
        rows *= t->ne[d];
    }
    if (s == 0) {
        s = t->ne[0]*sizeof(float);
    }
    return s % sizeof(float) == 0 ? (int64_t) (s/sizeof(float)) : -1;
}

// GGML_CUDA_FUSE_STRIDED_GATE=1: CONT(strided view) -> UNARY silu/sigmoid/softplus -> MUL(other) in one launch
// (the gated-attention output gate taken from an interleaved projection). 3 launches -> 1, no copy of the view.
static int fuse_strided_gate(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const bool on = PASCAL_ON("FUSE-STRIDED-GATE", kd_env_on("GGML_CUDA_FUSE_STRIDED_GATE"));
    if (!on || i + 2 >= g->n_nodes || g->nodes[i]->op != GGML_OP_CONT || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * ct = g->nodes[i];
    ggml_tensor * un = g->nodes[i + 1];
    ggml_tensor * mu = g->nodes[i + 2];
    const ggml_tensor * x = ct->src[0];
    if (un->op != GGML_OP_UNARY || un->src[0] != ct || mu->op != GGML_OP_MUL || (mu->src[0] != un && mu->src[1] != un)) {
        return 0;
    }
    const ggml_unary_op uop = ggml_get_unary_op(un);
    if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SOFTPLUS) {
        return 0;
    }
    const ggml_tensor * other = mu->src[0] == un ? mu->src[1] : mu->src[0];
    const int64_t xs = fuse_row_stride_f32(x);
    if (xs < 0 || ct->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || mu->type != GGML_TYPE_F32 ||
            other->type != GGML_TYPE_F32 || other == ct || other == un || !ggml_is_contiguous(ct) || !ggml_is_contiguous(un) ||
            !ggml_is_contiguous(other) || !ggml_is_contiguous(mu) || !ggml_are_same_shape(un, other) ||
            !ggml_are_same_shape(un, mu) || ggml_nelements(x) != ggml_nelements(mu) || x->ne[0] <= 0) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(g, i, { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL }, { i + 2 })) {
        return 0;
    }
    int out_nodes[] = { i + 2 };
    if (!ggml_cuda_check_fusion_memory_ranges(g, i, 3, out_nodes, 1)) {
        return 0;
    }
    PASCAL_FIRED("FUSE-STRIDED-GATE");
    ggml_cuda_op_cont_unary_mul(*ctx, x, xs, un, mu);
    return 2;
}

#define FUSE_VIEW_SUM_MAX 8

struct fuse_view_sum_args {
    const float * src[FUSE_VIEW_SUM_MAX];
    int64_t       stride[FUSE_VIEW_SUM_MAX];
};

// v = ((x0 + x1) + x2) + ... in graph order, then scale*v + bias as in scale_f32: bit-identical to the unfused chain
static __global__ void fuse_view_sum_scale_k(const fuse_view_sum_args a, const int n_src, float * dst, const int64_t k,
        const int64_t n0, const float scale, const float bias, const int has_scale) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;
    if (i >= k) {
        return;
    }
    const int64_t r = (int) i / (int) n0; // fuse_view_sum takes fewer than 2^30 elements
    const int64_t c = i - r*n0;
    float v = a.src[0][r*a.stride[0] + c];
#pragma unroll
    for (int t = 1; t < FUSE_VIEW_SUM_MAX; ++t) {
        if (t < n_src) {
            v = v + a.src[t][r*a.stride[t] + c];
        }
    }
    if (has_scale) {
        v = scale * v + bias;
    }
    dst[i] = v;
}

// GGML_CUDA_FUSE_VIEW_SUM=1: CONT(x0) -> [VIEW] ADD(x1) -> [VIEW] ADD(x2) ... [-> SCALE] in one launch, for a
// sum (or mean) over row-strided slices of one tensor. 1 + n_add (+ 1) launches -> 1.
static int fuse_view_sum(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const bool on = PASCAL_ON("FUSE-VIEW-SUM", kd_env_on("GGML_CUDA_FUSE_VIEW_SUM"));
    if (!on || g->nodes[i]->op != GGML_OP_CONT || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * ct = g->nodes[i];
    if (ct->type != GGML_TYPE_F32 || !ggml_is_contiguous(ct) || ct->ne[0] <= 0 || ggml_nelements(ct) >= (1 << 30)) {
        return 0;
    }
    fuse_view_sum_args a = {};
    a.src[0]    = (const float *) ct->src[0]->data;
    a.stride[0] = fuse_row_stride_f32(ct->src[0]);
    if (a.stride[0] < 0 || ggml_nelements(ct->src[0]) != ggml_nelements(ct) || ct->src[0]->ne[0] != ct->ne[0]) {
        return 0;
    }
    int idx[FUSE_VIEW_SUM_MAX + 1];
    ggml_op ops[FUSE_VIEW_SUM_MAX + 1];
    int n_idx = 0;
    idx[n_idx] = i;
    ops[n_idx++] = GGML_OP_CONT;
    int n_src = 1;
    const ggml_tensor * prev = ct;
    int j = i + 1;
    for (; j < g->n_nodes && n_src < FUSE_VIEW_SUM_MAX; ++j) {
        const ggml_tensor * n = g->nodes[j];
        if (n->op == GGML_OP_VIEW) {
            continue;
        }
        if (n->op != GGML_OP_ADD || n->src[0] != prev) {
            break;
        }
        const ggml_tensor * x = n->src[1];
        const int64_t xs = fuse_row_stride_f32(x);
        bool x_fused = false;
        for (int q = 0; q < n_idx; ++q) {
            x_fused = x_fused || g->nodes[idx[q]] == x;
        }
        if (xs < 0 || x_fused || n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) || !ggml_are_same_shape(n, ct) ||
                !ggml_are_same_shape(x, ct)) {
            break;
        }
        a.src[n_src]    = (const float *) x->data;
        a.stride[n_src] = xs;
        ++n_src;
        idx[n_idx] = j;
        ops[n_idx++] = GGML_OP_ADD;
        prev = n;
    }
    if (n_src < 2) {
        return 0;
    }
    float scale = 1.0f;
    float bias  = 0.0f;
    int has_scale = 0;
    if (j < g->n_nodes && g->nodes[j]->op == GGML_OP_SCALE && g->nodes[j]->src[0] == prev &&
            g->nodes[j]->type == GGML_TYPE_F32 && ggml_is_contiguous(g->nodes[j])) {
        memcpy(&scale, (const float *) g->nodes[j]->op_params + 0, sizeof(float));
        memcpy(&bias,  (const float *) g->nodes[j]->op_params + 1, sizeof(float));
        has_scale = 1;
        idx[n_idx] = j;
        ops[n_idx++] = GGML_OP_SCALE;
    }
    const int out = idx[n_idx - 1];
    if (!ggml_can_fuse_subgraph_ext(g, idx, n_idx, ops, &out, 1)) {
        return 0;
    }
    // the output may not overlap any read (the whole span is checked, views included, which is conservative)
    int out_nodes[] = { out };
    if (!ggml_cuda_check_fusion_memory_ranges(g, i, out - i + 1, out_nodes, 1)) {
        return 0;
    }
    ggml_tensor * dst = g->nodes[out];
    const int64_t k = ggml_nelements(dst);
    const int64_t nb = (k + 255) / 256;
    PASCAL_FIRED("FUSE-VIEW-SUM");
    fuse_view_sum_scale_k<<<nb, 256, 0, ctx->stream()>>>(a, n_src, (float *) dst->data, k, ct->ne[0], scale, bias, has_scale);
    CUDA_CHECK(cudaGetLastError());
    return out - i;
}
