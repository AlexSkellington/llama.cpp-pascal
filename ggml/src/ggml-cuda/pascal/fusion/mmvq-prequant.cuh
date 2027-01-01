// kd-fuse / 0018 / 0191 / 0192: MMVQ on a Q8_1 activation written by its producer.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/mmvq.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    lp0018_mul_mat_vec_q_impl(ctx, src0, src1, ids, dst, fusion, nullptr);
}

#include "ggml-pascal-modes.h"

// local patch kd-fuse: run node's ORIGINAL MMVQ on a Q8_1 activation that the producing kernel already wrote.
void kd_mul_mat_vec_q_prequant(ggml_backend_cuda_context & ctx, ggml_tensor * node, const void * q) {
    lp0018_mul_mat_vec_q_impl(ctx, node->src[0], node->src[1], node->op == GGML_OP_MUL_MAT_ID ? node->src[2] : nullptr,
        node, nullptr, q);
}

// local patch 0018: quantize nodes[0]->src[1] once, then run each node's ORIGINAL MMVQ on it, in the given order.
// The caller has validated every node (same src1, MMVQ-eligible, no aliasing). The buffer outlives all launches.
void lp0018_mul_mat_vec_q_group(ggml_backend_cuda_context & ctx, ggml_tensor * const * nodes, int n) {
    const ggml_tensor * x = nodes[0]->src[1];
    const int64_t padded = GGML_PAD(x->ne[0], MATRIX_ROW_PADDING);
    // local patch 0191: the activation written by the producing HC_PRE, if any (then no quantize launch here)
    const void * q_pre = padded == x->ne[0] ? lp0191_cached_q8(x) : nullptr;
    ggml_cuda_pool_alloc<char> q(ctx.pool());
    if (!q_pre) {
        q.alloc(x->ne[3]*x->ne[2]*x->ne[1]*padded*sizeof(block_q8_1)/QK8_1);
        const size_t ts = ggml_type_size(x->type);
        quantize_row_q8_1_cuda(x->data, x->type, q.get(),
                x->ne[0], x->nb[1]/ts, x->nb[2]/ts, x->nb[3]/ts, padded, x->ne[1], x->ne[2], x->ne[3], ctx.stream());
        q_pre = q.get();
    }
    // local patch 0192 (sm_61, GGML_CUDA_LP0192=1, default off): dense members whose launches turn out to be the same
    // kernel instantiation with the same shared arguments run two per launch; everything else is issued unchanged
    static const bool lp0192 = [] { const char * e = getenv("GGML_CUDA_LP0192"); return PASCAL_ON("0192", e != nullptr && atoi(e) != 0); }();
    bool rec_ok = lp0192 && n >= 2 && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_DP4A &&
        ggml_pascal_mode_on(ggml_pascal_fusion_matvec_mode());
    for (int k = 0; k < n && rec_ok; k++) {
        const ggml_tensor * d = nodes[k];
        rec_ok = d->op == GGML_OP_MUL_MAT && d->src[2] == nullptr && ggml_is_contiguous(d) && d->ne[2] == 1 && d->ne[3] == 1 &&
                 d->src[0]->ne[2] == 1 && d->src[0]->ne[3] == 1 &&
                 ggml_backend_buffer_get_usage(d->src[0]->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE;
    }
    if (rec_ok) {
        std::vector<lp0192_launch> rec;
        rec.reserve(n);
        lp0192_rec          = &rec;
        lp0192_rec_bypassed = false;
        for (int k = 0; k < n; k++) {
            GGML_ASSERT(nodes[k]->src[1] == x);
            lp0018_mul_mat_vec_q_impl(ctx, nodes[k]->src[0], x, nodes[k]->src[2], nodes[k], nullptr, q_pre);
        }
        lp0192_rec = nullptr;
        const auto same3 = [](const uint3 & a, const uint3 & b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
        const auto mergeable = [&](const lp0192_launch & a, const lp0192_launch & b) {
            return a.pair != nullptr && a.pair == b.pair && a.vy == b.vy && a.ncols_x == b.ncols_x &&
                same3(a.nchannels_y, b.nchannels_y) && a.stride_row_x == b.stride_row_x && a.stride_col_y == b.stride_col_y &&
                same3(a.channel_ratio, b.channel_ratio) && a.stride_channel_y == b.stride_channel_y &&
                same3(a.sample_ratio, b.sample_ratio) && a.stride_sample_y == b.stride_sample_y && a.ids_stride == b.ids_stride &&
                a.block_dims.x == b.block_dims.x && a.block_dims.y == b.block_dims.y && a.block_dims.z == b.block_dims.z &&
                a.nbytes_shared == b.nbytes_shared && a.stream == b.stream &&
                a.block_nums.y == 1 && a.block_nums.z == 1 && b.block_nums.y == 1 && b.block_nums.z == 1;
        };
        // every member's dst must be [rows, cols] with stride_col_dst == rows (the in-kernel bound of the merged grid)
        bool rows_ok = (int) rec.size() == n && !lp0192_rec_bypassed;
        for (int k = 0; k < n && rows_ok; k++) {
            rows_ok = rec[k].dst == nodes[k]->data && rec[k].stride_col_dst == (uint32_t) nodes[k]->ne[0] &&
                      nodes[k]->nb[1] == nodes[k]->ne[0]*sizeof(float);
        }
        static const bool lp0192_log = [] { const char * e = getenv("GGML_CUDA_LP0192_LOG"); return e != nullptr && atoi(e) != 0; }();
        static int lp0192_logged = 0;
        for (size_t k = 0; k < rec.size(); ) {
            if (rows_ok && k + 1 < rec.size() && mergeable(rec[k], rec[k + 1])) {
                PASCAL_FIRED("0192");
                rec[k].pair(rec[k], rec[k + 1]);
                PASCAL_FIRED_MODE("fusion-matvec", "auto");
                k += 2;
            } else {
                if (lp0192_log && lp0192_logged < 64 && (int) k < n) {
                    lp0192_logged++;
                    GGML_LOG_INFO("lp0192: %s (%s, %lld rows) launched alone (next member %s)\n", nodes[k]->name,
                        ggml_type_name(nodes[k]->src[0]->type), (long long) nodes[k]->ne[0],
                        k + 1 < rec.size() ? "has another kernel or arguments" : "none");
                }
                rec[k].single(rec[k]);
                k += 1;
            }
        }
        return;
    }
    for (int k = 0; k < n; k++) {
        GGML_ASSERT(nodes[k]->src[1] == x);
        lp0018_mul_mat_vec_q_impl(ctx, nodes[k]->src[0], x, nodes[k]->src[2], nodes[k], nullptr, q_pre);
    }
}

