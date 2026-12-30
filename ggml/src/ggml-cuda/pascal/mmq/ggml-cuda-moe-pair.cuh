// kt-prefill: two MUL_MAT_IDs on the same input run as a pair.
// Alex_C.T Pascal fork, D5 category "mmq". Fragment of ggml/src/ggml-cuda/ggml-cuda.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/mmq.md.
// local patch kt-prefill r3: a and b are two MUL_MAT_IDs that ggml_cuda_mul_mat_id would both run on the plain MMQ path,
// on the same input and the same ids, with no aliasing between b and anything a reads or writes
static bool ktp_same_view(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == b) {
        return true;
    }
    if (!a || !b || a->data != b->data || a->type != b->type) {
        return false;
    }
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (a->ne[d] != b->ne[d] || a->nb[d] != b->nb[d]) {
            return false;
        }
    }
    return true;
}

bool lp0018_overlap(const ggml_tensor * a, const ggml_tensor * b);
void lp0191_check(const ggml_cgraph * g, int i); // local patch 0191 (fusion.cu)
void lp0191_reset();

static bool ktp_moe_pair_ok(ggml_backend_cuda_context & ctx, const ggml_tensor * a, const ggml_tensor * b) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_KTP_MOE_PAIR"); return pascal_mmq_tiles_enabled() && !(e && e[0] == '0'); }();
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!on || cc != 610 || b->op != GGML_OP_MUL_MAT_ID || !(b->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return false;
    }
    const ggml_tensor * x   = a->src[1];
    const ggml_tensor * ids = a->src[2];
    if (!x || !ids || !ktp_same_view(x, b->src[1]) || !ktp_same_view(ids, b->src[2]) || x->type != GGML_TYPE_F32 ||
            ids->type != GGML_TYPE_I32 || !a->src[0] || !b->src[0] || a->src[0]->type != b->src[0]->type ||
            !ggml_are_same_shape(a->src[0], b->src[0]) || !ggml_are_same_shape(a, b)) {
        return false;
    }
    for (const ggml_tensor * y : {a, b}) {
        const ggml_tensor * w = y->src[0];
        if (y->type != GGML_TYPE_F32 || !ggml_is_quantized(w->type) || ggml_get_src_scale(y, 0) != nullptr ||
                y->src[3] != nullptr || y->ne[2] < 128 || y->ne[2] <= MMVQ_MOE_MAX_BATCH_SIZE ||
                ggml_cuda_should_use_mmq_few(w, x, ids, y, cc) || !ggml_cuda_should_use_mmq(w->type, cc, x->ne[2], w->ne[2]) ||
                !ktp_mmq_prec_q8(w->type, y, cc) ||
                ggml_nelements(y) > INT32_MAX) {
            return false;
        }
    }
    // b must not write anything a reads or writes, nor its own inputs
    return !lp0018_overlap(b, a) && !lp0018_overlap(b, x) && !lp0018_overlap(b, ids) && !lp0018_overlap(b, a->src[0]) &&
           !lp0018_overlap(b, b->src[0]) && !lp0018_overlap(a, x) && !lp0018_overlap(a, ids) && !lp0018_overlap(a, b->src[0]);
}

