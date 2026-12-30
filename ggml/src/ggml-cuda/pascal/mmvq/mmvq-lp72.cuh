// 0072 small-matrix MMVQ launch shape (IQ4_XS, 4..8 tokens).
// Alex_C.T Pascal fork, D5 category "mmvq". Fragment of ggml-cuda/mmvq.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/mmvq.md.
// local patch 0072: small-matrix MMVQ launch shape (IQ4_XS, 4..8 tokens); knobs are compile-time macros
#ifndef LP72_NW
#define LP72_NW 1
#endif
#ifndef LP72_RPB
#define LP72_RPB 2
#endif
#ifndef LP72_MMAX
#define LP72_MMAX 512
#endif
#ifndef LP72_KMAX
#define LP72_KMAX 512
#endif
static constexpr __host__ __device__ bool lp72_has(ggml_type type) {
    return type == GGML_TYPE_IQ4_XS;
}
// local patch 0145: tiny-K tier for the listed types (one or two warp passes of K blocks per row)
// per-type shapes from the 11-30 mvbench3 sweep (p0145/lp145sweep.sh, P5000): IQ4_NL 2 warps x 4 rows (Inkling MoE down
// 42.9 -> 38.0 us, bit-identical), IQ4_XS 1 x 4 up to 3 passes (Qwen3.6 MoE down 51.2 -> 25.2 us bit-identical, Inkling
// attn_gate 14.1 -> 12.1, gate_up 60.6 -> 57.2), Q8_0 1 x 4 (Qwen3.6 shexp down 9.4 -> 8.2, bit-identical).
// A sweep variant header (mmvq-lp145.h) defining LP145_NW / LP145_RPB / LP145_MAXPASS overrides every type uniformly.
#if __has_include("mmvq-lp145.h")
#include "mmvq-lp145.h"
#endif
static constexpr __host__ __device__ bool lp145_tiny(ggml_type type) {
    return type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K;
}
static constexpr __host__ __device__ int lp145_nw(ggml_type type) {
#ifdef LP145_NW
    return (void) type, LP145_NW;
#else
    return type == GGML_TYPE_IQ4_NL ? 2 : 1;
#endif
}
static constexpr __host__ __device__ int lp145_rpb(ggml_type type) {
#ifdef LP145_RPB
    return (void) type, LP145_RPB;
#else
    return (void) type, 4;
#endif
}
static constexpr __host__ __device__ int lp145_maxpass(ggml_type type) {
#ifdef LP145_MAXPASS
    return (void) type, LP145_MAXPASS;
#else
    return (type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q6_K) ? 1 : 2; // 0145b: 1 pass for IQ4_XS/Q4_K/Q6_K
#endif
}
static bool lp145_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_LP145");
        return pascal_mmvq_dispatch_enabled() && PASCAL_ON("0145", !e || atoi(e) != 0);
    }();
    return on;
}
