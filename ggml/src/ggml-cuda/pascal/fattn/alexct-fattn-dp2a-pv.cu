// Alex_C.T, 0256: launcher of the DP2A P.V decode tiles (kernel and notes: alexct-fattn-dp2a-pv-kernel.cuh)
// GGML_CUDA_PASCAL_FATTN_DECODE_PV=dp2a selects the quantized value path for eligible tiles.

#include "../../fattn-tile.cuh"
#include "alexct-fattn-dp2a-pv.cuh"

#if !defined(GGML_CUDA_NO_FA) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

#include "alexct-fattn-dp2a-pv-kernel.cuh"

static bool alexct_pv_type_ok(const ggml_tensor * t) {
    return (t->type == GGML_TYPE_IQ4_NL || t->type == GGML_TYPE_Q8_0) && t->nb[1] % ggml_type_size(t->type) == 0;
}

// six real heads per K/V head on the 8-column tile, as 0111 / 0067 (head 256, up to 5 queries)
static bool alexct_pv_fold(const ggml_tensor * dst) {
    return dst->src[0]->ne[0] == 256 && lp111_fold_shape(dst);
}

bool ggml_cuda_fattn_dp2a_pv_eligible(const ggml_tensor * dst, const int cc) {
    if (cc != GGML_CUDA_CC_DP4A || strcmp(lp_fattn_decode_qk_mode(), "off") == 0 || strcmp(lp_fattn_decode_pv_mode(), "dp2a") != 0) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * V = dst->src[2], * mask = dst->src[3];
    const bool alias = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    float max_bias, logit_softcap;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    return !alias && max_bias == 0.0f && logit_softcap == 0.0f && !dst->src[4] && !dst->src[5] && !ggml_flash_attn_ext_bias_is_indexed(dst) &&
        (Q->ne[0] == 128 || Q->ne[0] == 256) && K->ne[0] == Q->ne[0] && V->ne[0] == Q->ne[0] &&
        alexct_pv_type_ok(K) && alexct_pv_type_ok(V) && K->ne[1] % FATTN_KQ_STRIDE == 0 && lp31_decode_shape(Q, K) &&
        mask && mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && Q->ne[2] % K->ne[2] == 0 &&
        ((Q->ne[2]/K->ne[2]) % 8 == 0 || alexct_pv_fold(dst));
}

template <int kt, int vt, int D, int ncols1, bool fold>
static void alexct_pv_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    launch_fattn<D, ncols1, 8, char, char, fold>(ctx, dst, alexct_fattn_dp2a_pv<kt, vt, D, ncols1, 8, fold>,
        alexct_pv_nwarps(ncols1*8), 0, ALEXCT_PV_ROWS, false, false, false, false, 32);
}

template <int kt, int vt, int D, bool fold>
static void alexct_pv_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[0]->ne[1]) {
        case 1:  alexct_pv_launch<kt, vt, D, 1, fold>(ctx, dst); return;
        case 2:  alexct_pv_launch<kt, vt, D, 2, fold>(ctx, dst); return;
        case 3:  alexct_pv_launch<kt, vt, D, 3, fold>(ctx, dst); return;
        default: alexct_pv_launch<kt, vt, D, 4, fold>(ctx, dst); return;
    }
}

template <int kt, int vt>
static void alexct_pv_switch_D(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[0]->ne[0] == 128) {
        alexct_pv_switch_ncols1<kt, vt, 128, false>(ctx, dst);
    } else if (alexct_pv_fold(dst)) {
        alexct_pv_switch_ncols1<kt, vt, 256, true>(ctx, dst);
    } else {
        alexct_pv_switch_ncols1<kt, vt, 256, false>(ctx, dst);
    }
}

template <int kt>
static void alexct_pv_switch_V(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (dst->src[2]->type == GGML_TYPE_Q8_0) {
        alexct_pv_switch_D<kt, GGML_TYPE_Q8_0>(ctx, dst);
    } else {
        alexct_pv_switch_D<kt, GGML_TYPE_IQ4_NL>(ctx, dst);
    }
}

bool ggml_cuda_fattn_dp2a_pv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_cuda_fattn_dp2a_pv_eligible(dst, ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    if (dst->src[1]->type == GGML_TYPE_Q8_0) {
        alexct_pv_switch_V<GGML_TYPE_Q8_0>(ctx, dst);
    } else {
        alexct_pv_switch_V<GGML_TYPE_IQ4_NL>(ctx, dst);
    }
    PASCAL_FIRED("0256");
    PASCAL_FIRED_MODE("fattn-decode-pv", "dp2a");
    PASCAL_FIRED_MODE("fattn-decode-qk", "dp4a");
    return true;
}

#else

bool ggml_cuda_fattn_dp2a_pv_eligible(const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_fattn_dp2a_pv(ggml_backend_cuda_context &, ggml_tensor *) {
    return false;
}

#endif
