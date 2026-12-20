#include "fusion.cuh"
#include "graph.cuh"
#include "binbcast.cuh"
#include "dsv4-hc.cuh"
#include "fwht.cuh"
#include "fp8.cuh"
#include "gated_delta_net.cuh"
#include "inkling2.cuh"
#include "mmq.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "moe-weighted-reduction.cuh"
#include "norm.cuh"
#include "rope.cuh"
#include "snake.cuh"
#include "softcap.cuh"
#include "ssm-conv.cuh"
#include "ssm-scan.cuh"
#include "topk-moe.cuh"
#include "unary.cuh"
#include "mmf.cuh"
#include "kd-fuse.cuh"

#include <cstring>
#include <initializer_list>
#include <algorithm>
#include <array>
#include <unordered_set>
#include <vector>

// the weight scale forms that the fused gate/up/GLU kernels apply: per-tensor or per-expert, NVFP4 (mmvq/mmq) or F8 (mmvf)
static bool ggml_cuda_mm_weight_scale_fusable(const ggml_tensor * mm) {
    const ggml_tensor * s = ggml_get_src_scale(mm, 0);
    return s && s->type == GGML_TYPE_F32 && ggml_is_contiguous(s) &&
        ggml_nelements(s) == (mm->op == GGML_OP_MUL_MAT_ID ? mm->src[0]->ne[2] : 1) &&
        (mm->src[0]->type == GGML_TYPE_NVFP4 || mm->src[0]->type == GGML_TYPE_F8_E4M3);
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    if (ggml_get_src_scale(ffn_up, 0) || ggml_get_src_scale(ffn_gate, 0)) {
        if (!ggml_cuda_mm_weight_scale_fusable(ffn_up) || !ggml_cuda_mm_weight_scale_fusable(ffn_gate)) {
            return false;
        }
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_out   = has_bias ? ffn_up_bias   : ffn_up;
    const ggml_tensor * ffn_gate_out = has_bias ? ffn_gate_bias : ffn_gate;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const int64_t ne11  = is_mul_mat_id ? src1->ne[2] : src1->ne[1];
    // a MUL_MAT_ID with an F32 src1 keeps the MUL_MAT rule here, with a BF16 src1 it takes MMVF where
    // ggml_cuda_mul_mat_id does, since MMF can not read a BF16 src1
    const bool mul_mat_id_rule = is_mul_mat_id && src1->type == GGML_TYPE_BF16;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, src1->type, cc, warp_size, ne11, mul_mat_id_rule);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], src1->type, cc, warp_size, ne11, mul_mat_id_rule)) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_mul_mat_vec_q = ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) && !bad_padding_clear &&
                             (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && dst->type == GGML_TYPE_F32;

    // fusion is not universally faster on Pascal
    if (cc < GGML_CUDA_CC_VOLTA) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat_id
    if (tensor->op == GGML_OP_MUL_MAT_ID && ggml_cuda_should_use_mmq_few(src0, src1, tensor->src[2], cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            ggml_get_src_scale(up, 0) || ggml_get_src_scale(shared_up, 0) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) ||
            (y->type != GGML_TYPE_F32 && y->type != GGML_TYPE_BF16)) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: the MMVQ/MMQ choice of ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat; for MUL_MAT_ID the fused MMQ keeps the expert gate and up
    if (!is_id && ggml_cuda_should_use_mmq_few(x_up, y, nullptr, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16 && set_rows->type != GGML_TYPE_BF16) {
        return false;
    }

    // BF16 rope fuses into an F16 or BF16 cache, other ropes not into a BF16 cache
    if (rope->type == GGML_TYPE_BF16 ? set_rows->type == GGML_TYPE_F32 : set_rows->type == GGML_TYPE_BF16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    if (mode & GGML_ROPE_TYPE_MROPE) {
        int sections[4];
        memcpy(sections, (const int32_t *) rope->op_params + 11, sizeof(int) * 4);
        const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) || sect_dims <= 0) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // rs_replay: the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        int    j = node_idx + skip + 1;
        int    skip_in = skip;
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int i = 0;
        for (; i < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n)) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + i];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const ggml_tensor * s0 = n->src[0];
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) || d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float)) {
                break;
            }
            in_dst[i] = (float *) d->data;
            in_nb2[i] = d->nb[2] / sizeof(float);
            in_nb3[i] = d->nb[3] / sizeof(float);
            skip_in   = j - node_idx;
            ++i;
        }
        if (i == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    // scale_out*sigmoid(post) as the hc_post weights (qwen4exp hc_combine when inject was already scaled in hc_mix)
    std::initializer_list<enum ggml_op> hc_post_gate_ops_3 = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops_3, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 1];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 2, 1}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            sigmoid->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(sigmoid->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor * norm   = cgraph->nodes[node_idx];
        const ggml_tensor * mul    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * weight = mul->src[0] == norm ? mul->src[1] : mul->src[0];
        if (norm->src[0]->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            weight->type != GGML_TYPE_F32 || !ggml_is_vector(weight) || weight->ne[0] != norm->ne[0] ||
            !ggml_is_contiguous(weight)) {
            return false;
        }
        if (ops.size() == 3) {
            const ggml_tensor * add  = cgraph->nodes[node_idx + 2];
            const ggml_tensor * bias = add->src[0] == mul ? add->src[1] : add->src[0];
            if (ops.begin()[2] != GGML_OP_ADD || add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
                !ggml_is_vector(bias) || bias->ne[0] != norm->ne[0] || !ggml_is_contiguous(bias)) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // the mul operand is a norm weight, which model files store as F32;
        // the add operand is an F32 bias or a residual with the type of x
        const ggml_type type = rms_norm->type;
        if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || rms_norm->src[0]->type != type) {
            return false;
        }

        const ggml_tensor * mul_src = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (mul_src->type != GGML_TYPE_F32 || mul->type != type) {
            return false;
        }

        if (add) {
            const ggml_tensor * add_src = add->src[0] == mul ? add->src[1] : add->src[0];
            if ((add_src->type != GGML_TYPE_F32 && add_src->type != type) || add->type != type) {
                return false;
            }
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const char * b1 = b0 + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return a0 < b1 && b0 < a1;
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_CONT;
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 4];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = cgraph->nodes[i + n - 2];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || mm2->src[0] != sm || mm2->src[1] != ct) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        mm2->ne[0] != Q || mm2->ne[1] != ne || mm2->ne[2] != T || !ggml_is_contiguous(mm2)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS || !ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    const int outs[] = { i + 3, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, outs, 2) ||
        ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                // At one token each thread loads its own history into registers before
                // replacing that same channel and sequence range.
                if (t != cell || src != past || Ts != 1 || kw != 1 || cell->data != past->data ||
                        ch_s != K1 || seq_s < C*K1 || past->nb[1] != (size_t) ch_s*sizeof(float) ||
                        past->nb[2] != (size_t) seq_s*sizeof(float)) {
                    return 0;
                }
                static const bool allow_in_place_history = [] {
                    const char * env = std::getenv("GGML_CUDA_INKLING_SHORT_CONV_IN_PLACE");
                    return !env || env[0] != '0' || env[1] != '\0';
                }();
                if (!allow_in_place_history || ggml_cuda_info().devices[cuda_ctx->device].cc != GGML_CUDA_CC_DP4A) {
                    return 0;
                }
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = cur_in_place || Ts <= 8 ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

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
    static const bool on = kd_env_on("GGML_CUDA_LP152");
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
    lp152_rel_table_f32<<<grid, bs, 0, cuda_ctx->stream()>>>((const float *) W->data, (const float *) R->data, (const float *) S->data,
            (float *) sub->data, (int) n_rel, (int) n_ext, (int) (n_ext + 1), W->nb[1]/4, R->nb[1]/4, R->nb[2]/4,
            S->nb[1]/4, S->nb[2]/4, sub->nb[1]/4, sub->nb[2]/4);
    return 2;
}

// upstream PR #33868 (GDN conv state and prologue fusion), opt-in here: GGML_CUDA_GDN_FUSE=1 turns on both the node
// gathering in graph_optimize and the three fusions; without it the node order and kernels are the pascal ones
static bool ggml_cuda_gdn_fuse_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_FUSE"); return e && atoi(e) != 0; }();
    return on;
}

// conv history of a recurrent layer (build_conv_state_replay):
// GET_ROWS(hist, cols) -> CONCAT(win, x) -> the store (VIEW, RESHAPE, VIEW, CPY) -> TRANSPOSE -> CONT -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_hist(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CPY,
        GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * win   = nd[0];
    const ggml_tensor * cat   = nd[1];
    const ggml_tensor * tail  = nd[2];
    const ggml_tensor * store = nd[4];
    const ggml_tensor * conv  = nd[8];
    ggml_tensor *       silu  = nd[9];

    const ggml_tensor * hist = win->src[0];
    const ggml_tensor * cols = win->src[1];
    const ggml_tensor * x    = cat->src[1];
    const ggml_tensor * w    = conv->src[1];

    if (cat->src[0] != win || ggml_get_op_params_i32(cat, 0) != 1 || tail->src[0] != cat || tail->view_src != cat ||
        nd[5]->src[0] != tail || nd[5]->src[1] != store || nd[6]->src[0] != cat || nd[7]->src[0] != nd[6] ||
        conv->src[0] != nd[7] || silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const int64_t C      = cat->ne[0];
    const int64_t n_conv = win->ne[1];
    const int64_t n_t    = x->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_dst  = tail->ne[1];

    for (const ggml_tensor * t : { hist, win, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        hist->ne[0] != C || hist->ne[2] != S || cols->ne[0] != n_conv || cols->ne[1] != S || cols->nb[0] != sizeof(int32_t) ||
        x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) || !ggml_is_contiguous(silu) ||
        silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_dst columns
    if (n_dst < 1 || n_dst > n_conv + n_t || tail->ne[0] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] ||
        tail->nb[2] != cat->nb[2] || tail->view_offs != (size_t) (n_conv + n_t - n_dst)*cat->nb[1] || !ggml_are_same_shape(tail, store)) {
        return 0;
    }

    // the store views are views of the history outside the group
    const int     idxs[]    = { i, i + 1, i + 2, i + 5, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[5], ops[6], ops[7], ops[8], ops[9] };
    const int     outs[]    = { i + 5, i + 9 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 8, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the history itself
    if (hist->data != store->data || hist->nb[1] != store->nb[1] || hist->nb[2] != store->nb[2]) {
        return 0;
    }
    for (const ggml_tensor * src : { hist, cols, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != hist && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) hist->data;
    args.state_sc = 1;
    args.state_sj = hist->nb[1]/sizeof(float);
    args.state_ss = hist->nb[2]/sizeof(float);
    args.cols     = (const int32_t *) cols->data;
    args.cols_ss  = cols->nb[1]/sizeof(int32_t);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = 1;
    args.store_sj = store->nb[1]/sizeof(float);
    args.store_ss = store->nb[2]/sizeof(float);
    args.n_dst    = n_dst;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

// conv state of a recurrent layer without rollback (build_conv_state):
// CONCAT(state, x^T) -> the store (VIEW, VIEW, CPY) -> SSM_CONV -> SILU
static int ggml_cuda_try_fuse_ssm_conv_state(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cat   = nd[0];
    const ggml_tensor * tail  = nd[1];
    const ggml_tensor * store = nd[2];
    const ggml_tensor * conv  = nd[4];
    ggml_tensor *       silu  = nd[5];

    const ggml_tensor * state = cat->src[0];
    const ggml_tensor * xt    = cat->src[1];
    const ggml_tensor * w     = conv->src[1];

    if (ggml_get_op_params_i32(cat, 0) != 0 || xt->op != GGML_OP_TRANSPOSE || tail->src[0] != cat || tail->view_src != cat ||
        nd[3]->src[0] != tail || nd[3]->src[1] != store || conv->src[0] != cat || silu->src[0] != conv ||
        ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU) {
        return 0;
    }

    const ggml_tensor * x = xt->src[0];

    const int64_t n_conv = state->ne[0];
    const int64_t C      = cat->ne[1];
    const int64_t S      = cat->ne[2];
    const int64_t n_t    = x->ne[1];

    for (const ggml_tensor * t : { state, x, cat, tail, store, w, conv, (const ggml_tensor *) silu }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }
    // the kernel takes d_conv 4 and one thread per channel in blocks of 128
    if (n_conv != 3 || w->ne[0] != n_conv + 1 || w->ne[1] != C || C % 128 != 0 || n_t < 1 || n_t > 32 || cat->ne[3] != 1 ||
        state->ne[1] != C || state->ne[2] != S || x->ne[0] != C || x->ne[2] != S || !ggml_is_contiguous(cat) ||
        !ggml_is_contiguous(silu) || silu->ne[0] != C || silu->ne[1] != n_t || silu->ne[2] != S) {
        return 0;
    }
    // the store keeps the last n_conv columns of each channel, one row of the state per seq
    if (tail->ne[0] != n_conv || tail->ne[1] != C || tail->ne[2] != S || tail->nb[1] != cat->nb[1] || tail->nb[2] != cat->nb[2] ||
        tail->view_offs != (size_t) n_t*sizeof(float) || store->ne[0] != n_conv*C || store->ne[1] != S || store->ne[2] != 1 || store->ne[3] != 1) {
        return 0;
    }

    // the cell is a view of the state outside the group
    const int     idxs[]    = { i, i + 1, i + 3, i + 4, i + 5 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[3], ops[4], ops[5] };
    const int     outs[]    = { i + 3, i + 5 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 5, ops_ext, outs, 2)) {
        return 0;
    }

    // a thread reads the window of its channel before it stores, so the store may be the state itself
    if (state->data != store->data || state->nb[1] != n_conv*sizeof(float) || state->nb[2] != store->nb[1]) {
        return 0;
    }
    for (const ggml_tensor * src : { state, x, w }) {
        if (ggml_cuda_tensors_overlap(silu, src) || (src != state && ggml_cuda_tensors_overlap(store, src))) {
            return 0;
        }
    }

    ggml_cuda_ssm_conv_state args = {};
    args.state    = (const float *) state->data;
    args.state_sc = n_conv;
    args.state_sj = 1;
    args.state_ss = state->nb[2]/sizeof(float);
    args.x        = (const float *) x->data;
    args.x_st     = x->nb[1]/sizeof(float);
    args.x_ss     = x->nb[2]/sizeof(float);
    args.store    = (float *) store->data;
    args.store_sc = n_conv;
    args.store_sj = 1;
    args.store_ss = store->nb[1]/sizeof(float);
    args.n_dst    = n_conv;

    ggml_cuda_op_ssm_conv_state(*cuda_ctx, args, w, silu);
    return n - 1;
}

static const ggml_tensor * ggml_cuda_view_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// index of t in nodes [lo, hi), -1 if none
static int ggml_cuda_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// move the nodes `moved` (sorted) to right before node `end`, the other nodes keep their order
// state is what the moved nodes write in place (or null): no node in between may read or write it
static bool ggml_cuda_gather_nodes(ggml_cgraph * cgraph, const std::vector<int> & moved, int end, const ggml_tensor * state) {
    const int start = moved.front();

    std::vector<ggml_tensor *> run, kept;
    size_t k = 0;
    for (int j = start; j < end; ++j) {
        if (k < moved.size() && moved[k] == j) {
            run.push_back(cgraph->nodes[j]);
            ++k;
        } else {
            kept.push_back(cgraph->nodes[j]);
        }
    }
    if (k != moved.size()) {
        return false;
    }

    const auto is_moved = [&](const ggml_tensor * t) {
        return t && std::find(run.begin(), run.end(), t) != run.end();
    };
    for (const ggml_tensor * t : kept) {
        if (is_moved(t->view_src) || (state && ggml_cuda_view_root(t) == state)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src && (is_moved(src) || is_moved(src->view_src) || (state && ggml_cuda_view_root(src) == state))) {
                return false;
            }
        }
    }

    std::copy(kept.begin(), kept.end(), cgraph->nodes + start);
    std::copy(run.begin(), run.end(), cgraph->nodes + start + kept.size());
    return true;
}

// gather the nodes of ggml_cuda_try_fuse_ssm_conv_hist or ggml_cuda_try_fuse_ssm_conv_state that end at the SILU at
// silu_idx, and keep x until the SILU
// no batch size checks here, graph_optimize must give the same node order for every ubatch size
static void ggml_cuda_gather_ssm_conv_state(ggml_cgraph * cgraph, int silu_idx, ggml_backend_graph_optimize_params * params) {
    if (silu_idx < 5) {
        return;
    }
    ggml_tensor *       silu = cgraph->nodes[silu_idx];
    const ggml_tensor * conv = cgraph->nodes[silu_idx - 1];
    if (silu->op != GGML_OP_UNARY || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU || silu->src[0] != conv || conv->op != GGML_OP_SSM_CONV) {
        return;
    }

    // with rollback the conv reads CONT(TRANSPOSE(cat)), without it the concat
    const ggml_tensor * cat = conv->src[0];
    int                 end = silu_idx - 1;
    if (cat->op == GGML_OP_CONT && cat->src[0]->op == GGML_OP_TRANSPOSE && cgraph->nodes[silu_idx - 2] == cat &&
        cgraph->nodes[silu_idx - 3] == cat->src[0]) {
        cat = cat->src[0]->src[0];
        end = silu_idx - 3;
    }
    if (cat->op != GGML_OP_CONCAT) {
        return;
    }
    const bool          hist = end == silu_idx - 3;
    const ggml_tensor * win  = cat->src[0];
    const ggml_tensor * x    = hist ? cat->src[1] : cat->src[1]->src[0];
    if (hist ? win->op != GGML_OP_GET_ROWS : cat->src[1]->op != GGML_OP_TRANSPOSE) {
        return;
    }

    const int lo      = end - 128;
    const int cat_idx = ggml_cuda_node_idx(cgraph, cat, lo, end);
    if (cat_idx < 0) {
        return;
    }

    // the store: CPY(VIEW(cat), VIEW(state))
    const ggml_tensor * cpy = nullptr;
    for (int j = cat_idx + 1; j < end && cpy == nullptr; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == cat) {
            cpy = t;
        }
    }
    if (cpy == nullptr || cpy->src[1]->op != GGML_OP_VIEW) {
        return;
    }

    // the nodes of the run in graph order, the view of the state has a RESHAPE in front with rollback
    std::vector<const ggml_tensor *> run = { cat, cpy->src[0], cpy->src[1], cpy };
    if (hist) {
        run.insert(run.begin(), win);
        run.insert(run.begin() + 3, cpy->src[1]->src[0]);
    }
    std::vector<int> moved;
    for (const ggml_tensor * t : run) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? lo : moved.back() + 1, end);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, end, ggml_cuda_view_root(cpy->src[1]))) {
        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), silu);
    }
}

// gated delta net with its inputs (single gate):
// RMS_NORM -> SCALE (q), RMS_NORM -> SCALE (k), ADD(alpha, dt) -> SOFTPLUS -> MUL(a) -> RESHAPE (gate), SIGMOID (beta),
// GATED_DELTA_NET -> the stores of ggml_cuda_try_gdn_cache_fusion
static int ggml_cuda_try_fuse_gdn_prologue(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd  = cgraph->nodes + i;
    ggml_tensor *  gdn = nd[9];

    if (nd[1]->src[0] != nd[0] || nd[3]->src[0] != nd[2] || nd[5]->src[0] != nd[4] || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_SIGMOID ||
        gdn->src[0] != nd[1] || gdn->src[1] != nd[3] || gdn->src[3] != nd[7] || gdn->src[4] != nd[8]) {
        return 0;
    }

    const ggml_tensor * q     = nd[0]->src[0];
    const ggml_tensor * k     = nd[2]->src[0];
    const ggml_tensor * v     = gdn->src[2];
    const ggml_tensor * alpha = nd[4]->src[0];
    const ggml_tensor * dt    = nd[4]->src[1];
    const ggml_tensor * a     = nd[6]->src[1];
    const ggml_tensor * beta  = nd[8]->src[0];

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    for (int j = 0; j < n; ++j) {
        if (nd[j]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    for (const ggml_tensor * t : { q, k, alpha, dt, a, beta }) {
        if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
            return 0;
        }
    }

    // the kernel norms a row of 128 values per warp, as the rms_norm kernel does for aligned rows
    if (S_v != 128 || q->ne[0] != S_v ||
        !ggml_are_same_shape(q, nd[1]) || !ggml_are_same_shape(k, nd[3]) || !ggml_are_same_stride(q, k) ||
        !ggml_cuda_is_aligned(q, 16) || !ggml_cuda_is_aligned(k, 16) ||
        (uintptr_t) nd[1]->data % 16 != 0 || (uintptr_t) nd[3]->data % 16 != 0 ||
        ggml_get_op_params_f32(nd[0], 0) != ggml_get_op_params_f32(nd[2], 0) ||
        ggml_get_op_params_f32(nd[1], 0) != ggml_get_op_params_f32(nd[3], 0) ||
        ggml_get_op_params_f32(nd[1], 1) != 0.0f || ggml_get_op_params_f32(nd[3], 1) != 0.0f) {
        return 0;
    }

    // the gate and beta are one value per head, alpha is read with the strides of beta
    if (nd[7]->ne[0] != 1 || nd[7]->ne[1] != H || nd[7]->ne[2] != n_tokens || nd[7]->ne[3] != n_seqs || !ggml_are_same_shape(nd[7], beta) ||
        alpha->ne[0] != H || alpha->ne[1] != n_tokens || alpha->ne[2] != n_seqs || alpha->ne[3] != 1 ||
        !ggml_are_same_shape(alpha, nd[4]) || !ggml_are_same_shape(alpha, nd[6]) ||
        alpha->nb[0] != beta->nb[1] || alpha->nb[1] != beta->nb[2] || alpha->nb[2] != beta->nb[3] ||
        !ggml_is_contiguous(dt) || !ggml_is_contiguous(a) || dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H) {
        return 0;
    }

    // only together with the stores, and only where the kernel with the prologue runs
    ggml_cuda_gated_delta_net_fused_cache cache;
    const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + n - 1, cache);
    if (skip == 0 || !ggml_cuda_gated_delta_net_prologue_supported(cuda_ctx->device, gdn, cache)) {
        return 0;
    }

    // the group: the nodes above, the stores and their views of the gdn output, k, the gate and beta
    int     idxs[31];
    ggml_op ops_ext[31];
    int     outs[8];
    int     n_sub = 0;
    int     n_out = 0;
    for (int j = 0; j < n; ++j) {
        idxs[n_sub]      = i + j;
        ops_ext[n_sub++] = ops[j];
    }
    outs[n_out++] = i + n - 1;
    for (int j = i + n; j <= i + n - 1 + skip; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        const bool is_store = t->op == GGML_OP_CPY;
        const bool is_view  = t->op == GGML_OP_VIEW && (t->view_src == gdn || t->view_src == nd[3] || t->view_src == nd[6] || t->view_src == nd[8]);
        if (!is_store && !is_view) {
            continue;
        }
        if (n_sub == 31 || n_out == 8) {
            return 0;
        }
        idxs[n_sub]      = j;
        ops_ext[n_sub++] = t->op;
        if (is_store) {
            outs[n_out++] = j;
        }
    }
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops_ext, outs, n_out)) {
        return 0;
    }

    for (const ggml_tensor * src : { q, k, alpha, dt, a, beta }) {
        if (ggml_cuda_tensors_overlap(gdn, src)) {
            return 0;
        }
    }

    ggml_cuda_gated_delta_net_prologue pro = {};
    pro.q        = (const float *) q->data;
    pro.k        = (const float *) k->data;
    pro.sq1      = q->nb[1]/sizeof(float);
    pro.sq2      = q->nb[2]/sizeof(float);
    pro.sq3      = q->nb[3]/sizeof(float);
    pro.eps      = ggml_get_op_params_f32(nd[0], 0);
    pro.qk_scale = ggml_get_op_params_f32(nd[1], 0);
    pro.beta     = (const float *) beta->data;
    pro.sb1      = beta->nb[1]/sizeof(float);
    pro.sb2      = beta->nb[2]/sizeof(float);
    pro.sb3      = beta->nb[3]/sizeof(float);
    pro.alpha    = (const float *) alpha->data;
    pro.dt       = (const float *) dt->data;
    pro.a        = (const float *) a->data;

    ggml_cuda_op_gated_delta_net_prologue(*cuda_ctx, gdn, cache, pro);
    return n - 1 + skip;
}

// gather the nodes of ggml_cuda_try_fuse_gdn_prologue in front of the gdn at gdn_idx, and keep what the kernel reads
// in their place until the gdn. no batch size checks here (see ggml_cuda_gather_ssm_conv_state)
static void ggml_cuda_gather_gdn_prologue(ggml_cgraph * cgraph, int gdn_idx, ggml_backend_graph_optimize_params * params) {
    ggml_tensor * gdn = cgraph->nodes[gdn_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return;
    }

    const ggml_tensor * q    = gdn->src[0];
    const ggml_tensor * k    = gdn->src[1];
    const ggml_tensor * gate = gdn->src[3];
    const ggml_tensor * beta = gdn->src[4];
    if (q->op != GGML_OP_SCALE || q->src[0]->op != GGML_OP_RMS_NORM || k->op != GGML_OP_SCALE || k->src[0]->op != GGML_OP_RMS_NORM ||
        gate->op != GGML_OP_RESHAPE || gate->src[0]->op != GGML_OP_MUL || gate->src[0]->src[0]->op != GGML_OP_UNARY ||
        gate->src[0]->src[0]->src[0]->op != GGML_OP_ADD || beta->op != GGML_OP_UNARY) {
        return;
    }
    const ggml_tensor * mul = gate->src[0];
    const ggml_tensor * add = mul->src[0]->src[0];

    std::vector<int> moved;
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ q->src[0], q, k->src[0], k, add, mul->src[0], mul, gate, beta }) {
        const int idx = ggml_cuda_node_idx(cgraph, t, moved.empty() ? gdn_idx - 128 : moved.back() + 1, gdn_idx);
        if (idx < 0) {
            return;
        }
        moved.push_back(idx);
    }

    if (ggml_cuda_gather_nodes(cgraph, moved, gdn_idx, nullptr)) {
        for (ggml_tensor * t : { q->src[0]->src[0], k->src[0]->src[0], add->src[0], beta->src[0] }) {
            params->add_alloc_dep(params->user_data, t, gdn);
        }
    }
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_table(cuda_ctx, cgraph, i);
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}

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
            w->ne[0] != x->ne[0] || ncols < lp0148_min_ncols() || ncols > 4 ||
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
    static const bool enabled = kd_env_on("GGML_CUDA_LP0018");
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
    if (ggml_cuda_should_use_mmq_few(w, x, ids, cc)) {
        return false;
    }
    if (y->op == GGML_OP_MUL_MAT) {
        const int ws = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
        if (ggml_cuda_should_use_mmvf(w, x->type, cc, ws, x->ne[1], /*mul_mat_id =*/ false) ||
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
            sc->ne[2] != 1 || sc->ne[3] != 1 || sc->ne[1] < 1 || sc->ne[1] > 4 || sc->ne[0] > 4096) {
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

// 2. RMS_NORM -> MUL (weight) -> (reshapes) -> MUL_MAT (MMVQ) reading the MUL output
static int kd_fuse_norm_q8(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, int cc) {
    ggml_tensor * rms = g->nodes[i];
    if (rms->op != GGML_OP_RMS_NORM || i + 2 >= g->n_nodes ||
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
            y->ne[0] != 2048 || y->ne[1] < 1 || y->ne[1] > 4 || y->ne[2] != 1 || y->ne[3] != 1 || !ggml_is_contiguous(y) ||
            !ggml_is_contiguous(mm) || ((uintptr_t) w->data) % 8 != 0 || ((uintptr_t) y->data) % 8 != 0) {
        return 0;
    }
    const int ws = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (!ggml_cuda_should_use_mmvf(w, y->type, cc, ws, y->ne[1], /*mul_mat_id =*/ false)) {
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
    // may only be shared element for element; the two tiny outputs touch nothing else
    const ggml_tensor * outs[] = { mm, sig, mul, add };
    for (const ggml_tensor * o : outs) {
        if (lp0018_overlap(o, w) || lp0018_overlap(o, y)) {
            return 0;
        }
    }
    for (const ggml_tensor * o : { (const ggml_tensor *) mm, (const ggml_tensor *) sig }) {
        if (lp0018_overlap(o, sh) || lp0018_overlap(o, moe) || lp0018_overlap(o, mul) || lp0018_overlap(o, add)) {
            return 0;
        }
    }
    if (lp0018_overlap(mm, sig) || !kd_same_or_disjoint(mul, sh) || !kd_same_or_disjoint(mul, moe) ||
            !kd_same_or_disjoint(add, sh) || !kd_same_or_disjoint(add, moe) || !kd_same_or_disjoint(add, mul) ||
            !ggml_is_contiguous(sh) || !ggml_is_contiguous(moe)) {
        return 0;
    }
    if (!kd_shexp_tail(*ctx, mm, sig, mul, add)) {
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
    static const bool on_silu  = kd_env_on("GGML_CUDA_KD_FUSE_SILU");
    static const bool on_norm  = kd_env_on("GGML_CUDA_KD_FUSE_NORM");
    static const bool on_shexp = kd_env_on("GGML_CUDA_KD_FUSE_SHEXP");
    static const bool on_glu   = kd_env_on("GGML_CUDA_KD_FUSE_GLU");
    if (!ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    if (cc != GGML_CUDA_CC_DP4A) {
        return 0;
    }
    const ggml_op op = g->nodes[i]->op;
    if (on_silu && op == GGML_OP_SCALE) {
        return kd_fuse_scale_silu(ctx, g, i, cc);
    }
    if (on_norm && op == GGML_OP_RMS_NORM) {
        return kd_fuse_norm_q8(ctx, g, i, cc);
    }
    if (on_shexp && op == GGML_OP_MUL_MAT) {
        return kd_fuse_shexp_tail(ctx, g, i, cc);
    }
    if (on_glu && op == GGML_OP_GLU) {
        kd_fuse_glu_q8(ctx, g, i, cc, nodes_fused);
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
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0190"); return e == nullptr || atoi(e) != 0; }();   // on since 12-20 (=0 off)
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

static bool lp0191_fuse_hc_pre_q8(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i, std::vector<bool> & nodes_fused) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0191"); return e == nullptr || atoi(e) != 0; }();   // on since 12-20 (=0 off)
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
    bool consumer = false;
    for (int j = i + 1; j < std::min(g->n_nodes, i + 160) && !consumer; ++j) {
        const ggml_tensor * y = g->nodes[j];
        consumer = (y->op == GGML_OP_MUL_MAT || y->op == GGML_OP_MUL_MAT_ID) && y->src[1] && y->src[1]->data == hp->data;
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
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LP0193"); return e != nullptr && atoi(e) != 0; }();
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
    lp0193_gdn_gate(*ctx, (const float *) alpha->data, (const float *) dt->data, (const float *) a->data, (float *) mul->data,
        beta ? (const float *) beta->data : nullptr, sig ? (float *) sig->data : nullptr, (int) H, (int) (H*T), (int) sa1, (int) sb1);
    return sig ? j - i : 2;
}

// local patch kt-prefill r3 (sm_61, GGML_CUDA_KTP_FUSE_NORM=0 disables): prefill form of kd_fuse_norm_q8.
// RMS_NORM -> MUL (weight) -> (views) -> MUL_MAT on the MMQ path at >= 128 columns: the norm kernel also writes the MMQ
// Q8_1 activation of the MUL output, the MUL_MAT then skips its own quantization. Values and order as unfused.
static int ktp_fuse_norm_q8mmq(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const bool on = kd_env_on("GGML_CUDA_KTP_FUSE_NORM");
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
    static const bool on = kd_env_on("GGML_CUDA_KTP_FUSE_HC");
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
    static const bool on = kd_env_on("GGML_CUDA_FUSE_STRIDED_GATE");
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
    const int64_t r = i / n0;
    const int64_t c = i - r*n0;
    float v = a.src[0][r*a.stride[0] + c];
    for (int t = 1; t < n_src; ++t) {
        v = v + a.src[t][r*a.stride[t] + c];
    }
    if (has_scale) {
        v = scale * v + bias;
    }
    dst[i] = v;
}

// GGML_CUDA_FUSE_VIEW_SUM=1: CONT(x0) -> [VIEW] ADD(x1) -> [VIEW] ADD(x2) ... [-> SCALE] in one launch, for a
// sum (or mean) over row-strided slices of one tensor. 1 + n_add (+ 1) launches -> 1.
static int fuse_view_sum(ggml_backend_cuda_context * ctx, ggml_cgraph * g, int i) {
    static const bool on = kd_env_on("GGML_CUDA_FUSE_VIEW_SUM");
    if (!on || g->nodes[i]->op != GGML_OP_CONT || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const ggml_tensor * ct = g->nodes[i];
    if (ct->type != GGML_TYPE_F32 || !ggml_is_contiguous(ct) || ct->ne[0] <= 0) {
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
    fuse_view_sum_scale_k<<<nb, 256, 0, ctx->stream()>>>(a, n_src, (float *) dst->data, k, ct->ne[0], scale, bias, has_scale);
    CUDA_CHECK(cudaGetLastError());
    return out - i;
}

// try and fuse nodes and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, std::vector<bool> & nodes_fused) {
    if (const int n = fuse_strided_gate(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (const int n = fuse_view_sum(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i)) {
        return n;
    }

    // local patch 0190 (sm_61, on; GGML_CUDA_LP0190=0 off): hc combine + next mixer norm + Q8_1 + MMVQ
    if (const int n = lp0190_fuse_hc_post_norm_q8(cuda_ctx, cgraph, i)) {
        return n;
    }
    // local patch 0191 (sm_61, on; GGML_CUDA_LP0191=0 off): HC_PRE also writes the Q8_1 activation for its MMVQ consumers
    if (lp0191_fuse_hc_pre_q8(cuda_ctx, cgraph, i, nodes_fused)) {
        return 0;
    }
    // local patch 0193 (sm_61, GGML_CUDA_LP0193=1): linear-attention gate chain in one launch
    if (const int n = lp0193_fuse_gdn_gate(cuda_ctx, cgraph, i)) {
        return n;
    }

    // local patch kd-fuse (sm_61): returns the nodes to skip, or marks nodes_fused[i] (consumer computed early)
    if (const int n = kd_try_fuse(cuda_ctx, cgraph, i, nodes_fused)) {
        return n;
    }
    if (const int n = ktp_fuse_norm_q8mmq(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (const int n = ktp_fuse_hc_pre(cuda_ctx, cgraph, i)) {
        return n;
    }
    if (nodes_fused[i]) {
        return 0;
    }

    ggml_tensor * node = cgraph->nodes[i];

    // fuse a GLU into the Q8_1 activation quantization of the MMQ matmul consuming it (a few
    // nodes ahead after stream reordering); skip if any node between them overlaps its output.
    if (node->op == GGML_OP_GLU && cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_tensor * glu = cgraph->nodes[i];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int j_end = std::min(i + 8, cgraph->n_nodes);
        for (int j = i + 1; j < j_end; ++j) {
            ggml_tensor * dst = cgraph->nodes[j];
            if (dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            if (dst->src[1] != glu || ggml_is_empty(dst) || ggml_get_src_scale(dst, 0) != nullptr) {
                continue;
            }
            int idxs[2] = { i, j };
            const ggml_op ops[2] = { GGML_OP_GLU, dst->op };
            int out_nodes[1] = { j };
            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, out_nodes, 1) ||
                !ggml_cuda_should_fuse_glu_mmq(glu, dst, cc)) {
                break;
            }

            bool output_safe = true;
            for (int k = i + 1; k < j && output_safe; ++k) {
                output_safe = !ggml_cuda_tensors_overlap(dst, cgraph->nodes[k]);
                for (int s = 0; s < GGML_MAX_SRC && output_safe; ++s) {
                    const ggml_tensor * src = cgraph->nodes[k]->src[s];
                    output_safe = src == nullptr || !ggml_cuda_tensors_overlap(dst, src);
                }
                // Do not read weight or ids before an intervening write, including aliases.
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    for (const ggml_tensor * src : { dst->src[0], dst->src[2] }) {
                        if (src && ggml_cuda_tensors_overlap(src, cgraph->nodes[k])) {
                            output_safe = false;
                        }
                    }
                }
            }
            if (output_safe) {
                ggml_cuda_mul_mat_q(*cuda_ctx, dst->src[0], glu, dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr, dst, nullptr, true);
                nodes_fused[i] = true;
                nodes_fused[j] = true;
            }
            break;
        }
    }

    if (ggml_cuda_gdn_fuse_enabled() && node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_gdn_fuse_enabled() && node->op == GGML_OP_CONCAT) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    if (ggml_cuda_gdn_fuse_enabled() && node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            return n;
        }
    }

    // a scaled matmul only takes part in the gate/up/GLU fusion, which passes its weight scale on
    const bool scaled_mm = (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && ggml_get_src_scale(node, 0);

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    // local patch 0017: residual ADD -> RMS_NORM -> MUL(weight) in one kernel; the ADD result stays materialised
    if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_RMS_NORM && cgraph->nodes[i + 2]->op == GGML_OP_MUL) {
        const int     idx[]  = { i, i + 1, i + 2 };
        const ggml_op ops[]  = { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int     outs[] = { i, i + 2 };
        // NOT ggml_cuda_check_fusion_memory_ranges: the allocator builds the residual add in place (output == an input),
        // which that generic check rejects. lp0017_add_rms_norm_mul checks aliasing precisely itself.
        if (ggml_can_fuse_subgraph_ext(cgraph, idx, 3, ops, outs, 2) &&
                lp0017_add_rms_norm_mul(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
            return 2;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * denom   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP,
                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                    denom = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, denom, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up_n->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias_tensor;
                fusion_data.gate_bias  = gate_bias_tensor;
                fusion_data.x_scale    = ggml_get_src_scale(up_n, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate_n, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = op == GGML_OP_MUL_MAT_ID ? up->src[2] : nullptr;

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate->src[0];
                fusion_data.x_scale    = ggml_get_src_scale(up, 0);
                fusion_data.gate_scale = ggml_get_src_scale(gate, 0);
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1  = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    if (scaled_mm) {
        return 0;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // local patch 0023 v3: early kill switch keeps disabled A/B legs on the original matcher path.
    static const bool lp0023_enabled=kd_env_on("GGML_CUDA_LP0023");
    // Cross only operations that have no remaining GPU work.
    if (lp0023_enabled && node->op==GGML_OP_RMS_NORM && i+3<cgraph->n_nodes &&
        cgraph->nodes[i+1]->op==GGML_OP_MUL && cuda_ctx->stream_context().concurrent_events.empty()) {
        int j=i+2;
        while (j<std::min(cgraph->n_nodes,i+10) &&
               (ggml_cuda_is_view_or_noop(cgraph->nodes[j]) || lp0018_done.count(cgraph->nodes[j]))) ++j;
        if (j+1<cgraph->n_nodes && cgraph->nodes[j]->op==GGML_OP_UNARY && cgraph->nodes[j+1]->op==GGML_OP_MUL) {
            const int idx[]={i,i+1,j,j+1};
            const ggml_op ops[]={GGML_OP_RMS_NORM,GGML_OP_MUL,GGML_OP_UNARY,GGML_OP_MUL};
            const int outs[]={j+1};
            if (ggml_can_fuse_subgraph_ext(cgraph,idx,4,ops,outs,1)) {
                // local patch 0023d (sm_61, GGML_CUDA_LP0023_Q8=0 disables): when the next compute node is the MMVQ
                // that reads the gated-norm output (Qwen4 ssm_out), the norm kernel also writes its Q8_1 activation
                static const bool lp0023_q8=kd_env_on("GGML_CUDA_LP0023_Q8");
                ggml_tensor *gout=cgraph->nodes[j+1];
                const int cc=ggml_cuda_info().devices[cuda_ctx->device].cc;
                const int k=(lp0023_q8 && cc==GGML_CUDA_CC_DP4A && gout->ne[0]==128) ? kd_next_compute(cgraph,j+2,j+8) : -1;
                ggml_tensor *mm=k>=0 ? cgraph->nodes[k] : nullptr;
                const ggml_tensor *mx=mm ? mm->src[1] : nullptr;
                if (mm && mm->op==GGML_OP_MUL_MAT && mx && mx->data==gout->data && ggml_nelements(mx)==ggml_nelements(gout) &&
                        ggml_is_contiguous(gout) && mx->ne[0]%MATRIX_ROW_PADDING==0 && kd_prequant_ok(mm,mx,cc) &&
                        !lp0018_overlap(mm,gout) && !lp0018_overlap(mm,node->src[0]) &&
                        !lp0018_overlap(mm,cgraph->nodes[j]->src[0]) && !lp0018_overlap(mm,cgraph->nodes[i+1])) {
                    ggml_cuda_pool_alloc<char> q(cuda_ctx->pool(),kd_q8_1_bytes(mx,mx->ne[0]));
                    if (lp0023_gdn_gated_norm(*cuda_ctx,node,cgraph->nodes[i+1],cgraph->nodes[j],gout,q.get())) {
                        kd_mul_mat_vec_q_prequant(*cuda_ctx,mm,q.get());
                        return k-i;
                    }
                }
                if (lp0023_gdn_gated_norm(*cuda_ctx,node,cgraph->nodes[i+1],cgraph->nodes[j],gout)) {
                    return j+1-i;
                }
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_norm(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 2], nullptr, cgraph->nodes[i + 1]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    ggml_cuda_set_device(cuda_ctx->device);
    if (ggml_cuda_gdn_fuse_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            ggml_cuda_gather_ssm_conv_state(cgraph, i, params);
            ggml_cuda_gather_gdn_prologue(cgraph, i, params);
        }
    }
    for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
        if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                break;
            }
            if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                continue;
            }
            // Group both outputs before allocation so the shared result cannot alias intervening nodes.
            std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
            ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
            params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
            params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
            i += 5;
            break;
        }
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
        if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];
            const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
            if (ok && ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device)) {
                add_alloc_deps(i, i + 2);
                i += 2;
                continue;
            }
        }

        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            i += match.node_count - 1;
        }

        if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
            ggml_cuda_topk_moe_args args;
            const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
            std::vector<ggml_op>    ops;
            ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

            const ggml_tensor * node = cgraph->nodes[i];

            if (can_fuse) {
                const ggml_tensor * logits  = node->src[0];
                ggml_tensor *       weights = nullptr;
                ggml_tensor *       ids     = nullptr;

                if (!args.delayed_softmax) {
                    int out_nodes[2];  // nodes which can't be elided

                    if (args.sigmoid) {
                        ops.insert(ops.end(), { GGML_OP_UNARY });
                    } else if (args.sqrt_softplus) {
                        ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                    } else {
                        ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                    }
                    const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                    if (args.prob_bias) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 4;
                    } else {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                        out_nodes[0] = i_probs + 3;
                    }
                    ids = cgraph->nodes[out_nodes[0]];

                    if (args.norm) {
                        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS,
                                                args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV,
                                                GGML_OP_RESHAPE });
                    }
                    if (args.scale) {
                        ops.insert(ops.end(), { GGML_OP_SCALE });
                    }

                    weights      = cgraph->nodes[i + ops.size() - 1];
                    out_nodes[1] = i + ops.size() - 1;

                    if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                            ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                        add_alloc_deps(i, i + ops.size());
                        i += ops.size() - 1;
                    }
                }
            }
        }
    }
}
