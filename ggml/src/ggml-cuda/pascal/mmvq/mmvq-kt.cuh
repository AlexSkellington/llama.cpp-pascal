// kt: per-shape MMVQ launch shapes on sm_61.
// Alex_C.T Pascal fork, D5 category "mmvq". Fragment of ggml-cuda/mmvq.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/mmvq.md.
// local patch kt: Pascal (sm_61, P2000..P6000) per-shape MMVQ launch shapes for decode / verify matrices.
// Only the launch shape changes (warps, rows per block, and for tiny K lane groups per warp); the dot product
// code and every per-row summation order are untouched, so results are bit-identical to the default shapes.
// Entries that change the warp count are only listed where all K blocks fit in the warps that keep them (the
// dropped warps would only add zeros). GGML_CUDA_KT_MMVQ=0 disables.
struct kt_shape { int nw; int rpb; int g; };
static inline int lp166_default_rpb(int ncols, int nsm) {
#ifdef LP166_DEFAULT_RPB
    (void) nsm;
    return LP166_DEFAULT_RPB(ncols);
#else
    if (nsm >= 24) {
        // P6000 (30 SMs): rpb=8 wins 1..2 tok, rpb=4 wins 3..8 tok
        return ncols <= 2 ? 8 : 4;
    }
    // P5000 (20 SMs) down to P2000 (8 SMs): rpb=2 wins 1..2 & 5 tok (-5.5%, -29.5%), rpb=4 wins 3..4 tok (-0.8%, -44.3%)
    return (ncols == 3 || ncols == 4) ? 4 : 2;
#endif
}
#ifndef KD_KT_IQ4_ENTRIES
// local patch kd-kt: IQ4_XS K 256 (hc_*_up / output_hc_up), 1 warp of 4 groups x 8 lanes (ncols 1..5, bit-identical)
#define KD_KT_IQ4_ENTRIES \
    { GGML_TYPE_IQ4_XS, 1, 1, 4096, 8192, 1, 4, 4 }, \
    { GGML_TYPE_IQ4_XS, 2, 1, 4096, 8192, 1, 4, 4 }, \
    { GGML_TYPE_IQ4_XS, 3, 1, 4096, 8192, 1, 2, 4 }, \
    { GGML_TYPE_IQ4_XS, 4, 1, 4096, 8192, 1, 2, 4 }, \
    { GGML_TYPE_IQ4_XS, 5, 1, 4096, 8192, 1, 2, 4 }, \
    { GGML_TYPE_IQ4_XS, 6, 1, 4096, 8192, 1, 2, 4 }, \
    { GGML_TYPE_IQ4_XS, 7, 1, 4096, 8192, 1, 2, 4 }, \
    { GGML_TYPE_IQ4_XS, 8, 1, 4096, 8192, 1, 2, 4 },
#endif
struct kt_entry { ggml_type type; int ncols; int kblocks; int mmin; int mmax; int nw; int rpb; int g; };
static constexpr kt_entry kt_table[] = {
    // type            cols  K blocks  rows (per card x0.5..x2)  warps rows/blk groups
    { GGML_TYPE_Q8_0,   2,    16,   512,   2048, 2, 4, 1 }, // K 512 ffn_down_shexp
    { GGML_TYPE_Q8_0,   3,    16,   512,   2048, 2, 4, 1 },
    { GGML_TYPE_Q8_0,   3,    64,   128,    256, 4, 2, 1 }, // K 2048 narrow rows (512 rows uses default 4x4: -7.9% P6000, -5.3% P5000)
    { GGML_TYPE_Q8_0,   1,   256,    65,    260, 4, 2, 1 }, // K 8192 hc down_inject
    { GGML_TYPE_Q8_0,   3,   256,    65,    260, 4, 2, 1 },
    { GGML_TYPE_Q6_K,   1,     1,  2048,   8192, 1, 2, 2 }, // K 256 hc up (1..5 tok, removes 2x cliff at 4..5 tok)
    { GGML_TYPE_Q6_K,   2,     1,  2048,   8192, 1, 2, 2 },
    { GGML_TYPE_Q6_K,   3,     1,  2048,   8192, 1, 2, 2 },
    { GGML_TYPE_Q6_K,   4,     1,  2048,   8192, 1, 2, 2 },
    { GGML_TYPE_Q6_K,   5,     1,  2048,   8192, 1, 2, 2 },
    { GGML_TYPE_Q6_K,   6,     1,  2048,   8192, 1, 2, 2 },
    { GGML_TYPE_Q6_K,   7,     1,  2048,   8192, 1, 2, 2 },
    { GGML_TYPE_Q6_K,   8,     1,  2048,   8192, 1, 2, 2 },
    { GGML_TYPE_Q6_K,   1,     8, 62080, 248320, 2, 4, 1 }, // K 2048 output.weight
    { GGML_TYPE_Q5_K,   3,     8,  3072,  12288, 2, 2, 1 }, // K 2048 attn_qkv_gate
    // local patch kd-kt: IQ4_XS K 256 = one block per row, 8 lanes per block -> 4 lane groups of 8 lanes
    KD_KT_IQ4_ENTRIES
    // local patch 0166: Q8_0 K 256 (hc_*_up / output_hc_up): 8 K blocks x 4 lanes = one warp, 1..5 columns.
    // Never matched by the loop in kt_pick (mmin > mmax); lp166_default_rpb / GGML_CUDA_LP166_RPB selects one.
    { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 4, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 4, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 4, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 4, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 5, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 5, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 5, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 5, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 6, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 6, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 6, 8, 1, 0, 1, 4, 1 },
    { GGML_TYPE_Q8_0, 7, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 7, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 7, 8, 1, 0, 1, 4, 1 },
    { GGML_TYPE_Q8_0, 8, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 8, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 8, 8, 1, 0, 1, 4, 1 },
    // Skinny Q8_0 (kblocks >= 16, nrows <= max(32, 2*nsm), 1..3 cols): same nw=4 as default with rpb=1
    // (bit-identical: multiplies active blocks 4x on 24-row projections: -20.6%/-8.7%/-11.8% P6000, -17.3%/-8.1%/-10.2% P5000).
    { GGML_TYPE_Q8_0, 1, 16, 1, 0, 4, 1, 1 },
    { GGML_TYPE_Q8_0, 2, 16, 1, 0, 4, 1, 1 },
    { GGML_TYPE_Q8_0, 3, 16, 1, 0, 4, 1, 1 },
    { GGML_TYPE_Q8_0, 4, 16, 1, 0, 4, 1, 1 },
    { GGML_TYPE_Q8_0, 5, 16, 1, 0, 2, 1, 1 },
    { GGML_TYPE_Q8_0, 6, 16, 1, 0, 2, 1, 1 },
    { GGML_TYPE_Q8_0, 7, 16, 1, 0, 2, 1, 1 },
    { GGML_TYPE_Q8_0, 8, 16, 1, 0, 1, 1, 1 },
    // local patch pf-rpb: IQ4_XS K >= 2048, 4 warps (0010 default: 2) with 2/4/8 rows at 1 column, 1/4 at 2..3.
    { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 2, 1 }, { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 4, 1 }, { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 8, 1 },
    { GGML_TYPE_IQ4_XS, 2, 8, 1, 0, 4, 1, 1 }, { GGML_TYPE_IQ4_XS, 2, 8, 1, 0, 4, 4, 1 },
    { GGML_TYPE_IQ4_XS, 3, 8, 1, 0, 4, 1, 1 }, { GGML_TYPE_IQ4_XS, 3, 8, 1, 0, 4, 4, 1 },
};
static constexpr __host__ __device__ bool kt_listed(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS; // + kd-kt
}
static constexpr bool kt_compiled(ggml_type type, int ncols, int nw, int rpb, int g) {
    for (const kt_entry & e : kt_table) {
        if (e.type == type && e.ncols == ncols && e.nw == nw && e.rpb == rpb && e.g == g) {
            return true;
        }
    }
    return false;
}
static bool kt_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_KT_MMVQ");
        return pascal_mmvq_dispatch_enabled() && PASCAL_ON("kt", !e || atoi(e) != 0);
    }();
    return on;
}
// local patch pf-rpb (opt-in, sm_61): GGML_CUDA_PF_DENSE_RPB=r1,r2,r3 sets the rows per block of dense IQ4_XS MMVQ with
// K >= 2048 at 1, 2 and 3 columns (0 = default; kernels are compiled for 2/4/8 at 1 column and 1/4 at 2..3).
static int pf_dense_rpb(int ncols) {
    static const std::array<int, 3> v = [] {
        std::array<int, 3> a = {0, 0, 0};
        const char * e = getenv("GGML_CUDA_PF_DENSE_RPB");
        const char * mode = pascal_mmvq_dispatch_mode(e != nullptr);
        if (strcmp(mode, "pf-rpb") == 0 && PASCAL_ON("pf-rpb", true)) {
            a = {4, 4, 4};
        }
        if (e && a[0]) {
            sscanf(e, "%d,%d,%d", &a[0], &a[1], &a[2]);
        }
        return a;
    }();
    return ncols >= 1 && ncols <= 3 ? v[ncols - 1] : 0;
}

static kt_shape kt_pick(ggml_type type, int ncols, int kblocks, int nrows, int nsm) {
    if (type == GGML_TYPE_Q8_0 && kblocks == 8 && pascal_mmvq_dispatch_enabled() && PASCAL_ON("0166", true) && nrows >= 1024 && ncols >= 1 && ncols <= 8) { // local patch 0166
        static const int env_rpb = [] { const char * e = getenv("GGML_CUDA_LP166_RPB"); return e ? atoi(e) : -1; }();
        const int rpb = env_rpb >= 0 ? env_rpb : lp166_default_rpb(ncols, nsm);
        if (rpb == 1 || rpb == 2 || rpb == 4 || rpb == 8) {
            PASCAL_FIRED("0166");
            PASCAL_FIRED_MODE("mmvq-dispatch", "auto");
            return {1, rpb, 1};
        }
        if (rpb == 0) {
            return {0, 0, 1};
        }
    }
    if (type == GGML_TYPE_Q8_0 && kblocks >= 16 && ncols >= 1 && ncols <= 8) {
        // Skinny Q8_0 matrices under-fill Pascal SMs at default rpb=4/2; drop to rpb=1 with matching default nw (bit-identical).
        const int skinny_max = nsm * 2 > 32 ? nsm * 2 : 32;
        if (nrows <= skinny_max) {
            PASCAL_FIRED("kt");
            PASCAL_FIRED_MODE("mmvq-dispatch", "auto");
            return {ncols <= 4 ? 4 : (ncols <= 7 ? 2 : 1), 1, 1};
        }
    }
    if (type == GGML_TYPE_IQ4_XS) { // local patch kd-kt: GGML_CUDA_KD_KT=0 restores the unmodified IQ4_XS dispatch
        static const bool kd_kt = [] { const char * e = getenv("GGML_CUDA_KD_KT"); return pascal_mmvq_dot_enabled() && PASCAL_ON("kd-kt", !e || atoi(e) != 0); }();
        if (!kd_kt) {
            return {0, 0, 1};
        }
        const int pf_rpb = pf_dense_rpb(ncols);
        if (kblocks >= 8 && (pf_rpb == 1 || pf_rpb == 2 || pf_rpb == 4 || (pf_rpb == 8 && ncols == 1)) && nrows % pf_rpb == 0) { // local patch pf-rpb
            PASCAL_FIRED("pf-rpb");
            PASCAL_FIRED_MODE("mmvq-dispatch", "pf-rpb");
            return {4, pf_rpb, 1};
        }
    }
    for (const kt_entry & e : kt_table) {
        if (e.type == type && e.ncols == ncols && e.kblocks == kblocks && nrows >= e.mmin && nrows <= e.mmax) {
            if (type == GGML_TYPE_IQ4_XS) {
                PASCAL_FIRED("kd-kt");
                PASCAL_FIRED_MODE("mmvq-dot", "dp4a");
            } else {
                PASCAL_FIRED("kt");
                PASCAL_FIRED_MODE("mmvq-dispatch", "auto");
            }
            return {e.nw, e.rpb, e.g};
        }
    }
    return {0, 0, 1};
}
