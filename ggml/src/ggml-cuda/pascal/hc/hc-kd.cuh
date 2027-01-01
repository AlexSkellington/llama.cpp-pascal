// kd-hc: DSV4 hyper-connection kernels at decode sizes.
// Alex_C.T Pascal fork, D5 category "hc". Fragment of ggml-cuda/dsv4-hc.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/hc.md.
// local patch kd-hc (Pascal sm_61, decode sizes): same per-element float expressions as dsv4_hc_pre_f32 / dsv4_hc_post_f32,
// with 32-bit index math; hc_post (identity comb) gives each thread one (i0, token) and all hc streams, so x and the
// token's index math are shared. Bit-identical (kd-bench + cmp). GGML_CUDA_KD_HC=0 disables.
template <bool gated>
static __global__ void kd_hc_pre_f32(
        const float * __restrict__ x, const float * __restrict__ weights, float * __restrict__ dst,
        const int n_embd, const int hc, const int nr,
        const int sx0, const int sx1, const int sx2, const int sw0, const int sw1, const int sw2, const int sd0, const int sd1,
        const float scale) {
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= nr) {
        return;
    }
    const int i0 = ir % n_embd;
    const int it = ir / n_embd;

    float sum = 0.0f;
    for (int ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

template <bool gated>
static __global__ void kd_hc_post_f32(
        const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post, float * __restrict__ dst,
        const int n_embd, const int hc, const int nr,
        const int sx0, const int sx1, const int sr0, const int sr1, const int sr2, const int sp0, const int sp1,
        const int sd0, const int sd1, const int sd2, const float gate_scale_in, const float gate_scale_out) {
    const int ir = blockIdx.x * blockDim.x + threadIdx.x;
    if (ir >= nr) {
        return;
    }
    const int i0 = ir % n_embd;
    const int it = ir / n_embd;
    const float xv = x[i0*sx0 + it*sx1];
    for (int idst = 0; idst < hc; ++idst) {
        float p = post[idst*sp0 + it*sp1];
        if constexpr (gated) {
            p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
        }
        float sum = xv * p;
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
        dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
    }
}

#include "ggml-pascal-modes.h"

static bool kd_hc_on() {
    static const bool on = kd_env_on("GGML_CUDA_KD_HC");
    return on && ggml_pascal_mode_on(ggml_pascal_hc_mode());
}

static bool kd_hc_fits(std::initializer_list<int64_t> v) {
    for (int64_t a : v) {
        if (a < 0 || a > (int64_t(1) << 30)) {
            return false;
        }
    }
    return true;
}
