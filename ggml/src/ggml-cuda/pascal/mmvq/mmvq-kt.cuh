// kt: per-shape MMVQ launch shapes on sm_61.
// Alex_C.T Pascal fork, D5 category "mmvq". Fragment of ggml-cuda/mmvq.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/mmvq.md.
// local patch kt: Pascal (sm_61, P5000) per-shape MMVQ launch shapes for the Qwen4-35B-A3B decode / verify matrices.
// Only the launch shape changes (warps, rows per block, and for Q6_K tiny K two 16-lane groups per warp); the dot product
// code and every per-row summation order are untouched, so results are bit-identical to the default shapes (checked on
// random data for every entry, kt-bench + cmp, 2026-12-04). Entries that change the warp count are only listed where all
// K blocks fit in the warps that keep them (the dropped warps would only add zeros). GGML_CUDA_KT_MMVQ=0 disables.
struct kt_shape { int nw; int rpb; int g; };
#ifndef LP166_DEFAULT_RPB
#define LP166_DEFAULT_RPB(ncols) ((ncols) == 1 ? 0 : 2) // local patch 0166: 2-3 cols 27.8 -> 16.9 us (nsys sweep 12-06); 1 col keeps 0145 (14.8 us)
#endif
#ifndef KD_KT_IQ4_ENTRIES
// local patch kd-kt: IQ4_XS K 256 (hc_*_up / output_hc_up of the all-IQ4_XS Qwen4 GGUF), 1 warp of 4 groups x 8 lanes
// kd-bench medians, P5000, 8192 rows, 2 rounds: 1 col 11.23 -> 7.28 us, 2 cols 24.10 -> 8.03, 3 cols 32.95 -> 8.70
#define KD_KT_IQ4_ENTRIES \
    { GGML_TYPE_IQ4_XS, 1, 1, 4096, 8192, 1, 4, 4 }, \
    { GGML_TYPE_IQ4_XS, 2, 1, 4096, 8192, 1, 4, 4 }, \
    { GGML_TYPE_IQ4_XS, 3, 1, 4096, 8192, 1, 2, 4 },
#endif
struct kt_entry { ggml_type type; int ncols; int kblocks; int mmin; int mmax; int nw; int rpb; int g; };
static constexpr kt_entry kt_table[] = {
    // type            cols  K blocks  rows (per card x0.5..x2)  warps rows/blk groups    default shape: default -> patched, us (kt-bench, P5000)
    { GGML_TYPE_Q8_0,   2,    16,   512,   2048, 2, 4, 1 }, // K 512 ffn_down_shexp   4x2: 5.19 -> 4.71
    { GGML_TYPE_Q8_0,   3,    16,   512,   2048, 2, 4, 1 }, //                        4x4: 5.45 -> 4.92
    { GGML_TYPE_Q8_0,   3,    64,   128,    512, 4, 2, 1 }, // K 2048 shexp gate/up   4x4: 4.69 -> 4.57
    { GGML_TYPE_Q8_0,   1,   256,    65,    260, 4, 2, 1 }, // K 8192 hc down_inject  4x4: 7.62 -> 7.31
    { GGML_TYPE_Q8_0,   3,   256,    65,    260, 4, 2, 1 }, //                        4x4: 8.20 -> 7.95
    { GGML_TYPE_Q6_K,   1,     1,  2048,   8192, 1, 2, 2 }, // K 256 hc up            2x8: 12.99 -> 6.34
    { GGML_TYPE_Q6_K,   2,     1,  2048,   8192, 1, 2, 2 }, //                        2x4: 12.25 -> 6.88
    { GGML_TYPE_Q6_K,   3,     1,  2048,   8192, 1, 2, 2 }, //                        2x4: 16.05 -> 7.57
    { GGML_TYPE_Q6_K,   1,     8, 62080, 248320, 2, 4, 1 }, // K 2048 output.weight   2x8: 932.9 -> 921.0
    { GGML_TYPE_Q5_K,   3,     8,  3072,  12288, 2, 2, 1 }, // K 2048 attn_qkv_gate  1x2: 47.05 -> 45.04
    // local patch kd-kt (2026-12-05): IQ4_XS K 256 = one block per row, 8 lanes per block -> 4 lane groups of 8 lanes
    KD_KT_IQ4_ENTRIES
    // local patch 0166: Q8_0 K 256 (hc_*_up / output_hc_up of the all-integer Qwen4 GGUF): 8 K blocks x 4 lanes = one warp,
    // so 1 warp per block keeps every lane busy (the default 4 warps leave 3 idle: they add exact zeros, bit-identical).
    // Never matched by the loop in kt_pick (mmin > mmax); lp166_pick selects one, GGML_CUDA_LP166_RPB=1/2/4/8 for sweeps, 0 = off.
    { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 1, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 2, 8, 1, 0, 1, 8, 1 },
    { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 1, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 2, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 4, 1 }, { GGML_TYPE_Q8_0, 3, 8, 1, 0, 1, 8, 1 },
    // local patch pf-rpb: IQ4_XS K >= 2048, 4 warps (0010 default: 2) with 2/4/8 rows at 1 column, 1/4 at 2..3. Never matched by the loop
    // in kt_pick (mmin > mmax); pf_dense_rpb selects one when GGML_CUDA_PF_DENSE_RPB is set.
    { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 2, 1 }, { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 4, 1 }, { GGML_TYPE_IQ4_XS, 1, 8, 1, 0, 4, 8, 1 },
    { GGML_TYPE_IQ4_XS, 2, 8, 1, 0, 4, 1, 1 }, { GGML_TYPE_IQ4_XS, 2, 8, 1, 0, 4, 4, 1 },
    { GGML_TYPE_IQ4_XS, 3, 8, 1, 0, 4, 1, 1 }, { GGML_TYPE_IQ4_XS, 3, 8, 1, 0, 4, 4, 1 },
    // (rpb 8 at 2-3 columns is left out: nvcc 12.0 sm_61 gives it a 64/96-byte stack frame and 126-151 registers.)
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
// K >= 2048 at 1, 2 and 3 columns (0 = default; kernels are compiled for 2/4/8 at 1 column and 1/4 at 2..3). Idea from
// PascalForge 02. It runs 4 warps where the default uses 2, which changes the per-warp K split: not bit-identical.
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

static kt_shape kt_pick(ggml_type type, int ncols, int kblocks, int nrows) {
    if (type == GGML_TYPE_Q8_0 && kblocks == 8 && pascal_mmvq_dispatch_enabled() && PASCAL_ON("0166", true) && nrows >= 1024 && ncols >= 1 && ncols <= 3) { // local patch 0166
        static const int env_rpb = [] { const char * e = getenv("GGML_CUDA_LP166_RPB"); return e ? atoi(e) : -1; }();
        const int rpb = env_rpb >= 0 ? env_rpb : LP166_DEFAULT_RPB(ncols);
        if (rpb == 1 || rpb == 2 || rpb == 4 || rpb == 8) {
            PASCAL_FIRED("0166");
            PASCAL_FIRED_MODE("mmvq-dispatch", "auto");
            return {1, rpb, 1};
        }
        if (rpb == 0) {
            return {0, 0, 1};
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

