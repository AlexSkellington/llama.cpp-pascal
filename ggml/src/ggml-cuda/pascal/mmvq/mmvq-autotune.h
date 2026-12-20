#pragma once
// local patch 0010 table, hand-maintained (its generator tools/autotune/atgen.py is not in this tree).
// Tuning data from atpick2 and ALSWEEP46 (16 uniform variants, 2026-11-02).
#define MMVQ_AUTOTUNE 1
static constexpr __host__ __device__ int mmvq_at_nw(ggml_type type, int ncols_dst, bool, bool) {
    switch (type) {
        case GGML_TYPE_IQ3_S:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 2;
                case 3: return 2;
                case 4: return 1;
                case 5: return 1;
                case 6: return 2;
                case 7: return 1;
                case 8: return 2;
                default: return 0;
            }
        case GGML_TYPE_IQ4_NL:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 2;
                case 3: return 2;
                case 4: return 2;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_IQ4_XS:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 2;
                case 3: return 2;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q3_K:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 2;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q4_K:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q5_K:
            switch (ncols_dst) {
                case 1: return 1;
                case 2: return 1;
                case 3: return 1;
                case 4: return 1;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q6_K:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 2;
                case 3: return 2;
                case 4: return 2;
                case 5: return 1;
                case 6: return 1;
                case 7: return 1;
                case 8: return 1;
                default: return 0;
            }
        case GGML_TYPE_Q8_0:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 2;
                case 6: return 2;
                case 7: return 2;
                case 8: return 1;
                default: return 0;
            }
        default:
            return 0;
    }
}
static constexpr __host__ __device__ int mmvq_at_rpb(ggml_type type, int ncols_dst, bool, int) {
    switch (type) {
        case GGML_TYPE_IQ3_S:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 4;
                case 3: return 4;
                case 4: return 8;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_IQ4_NL:
            switch (ncols_dst) {
                case 1: return 8;
                case 2: return 4;
                case 3: return 8;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_IQ4_XS:
            switch (ncols_dst) {
                case 1: return 2;
                case 2: return 4;
                case 3: return 4;
                case 4: return 8;
                case 5: return 8;
                case 6: return 8;
                case 7: return 8;
                case 8: return 8;
                default: return 0;
            }
        case GGML_TYPE_Q3_K:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q4_K:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 2;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q5_K:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 2;
                case 3: return 2;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q6_K:
            switch (ncols_dst) {
                case 1: return 8;
                case 2: return 4;
                case 3: return 4;
                case 4: return 4;
                case 5: return 4;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        case GGML_TYPE_Q8_0:
            switch (ncols_dst) {
                case 1: return 4;
                case 2: return 2;
                case 3: return 4;
                case 4: return 2;
                case 5: return 2;
                case 6: return 4;
                case 7: return 4;
                case 8: return 4;
                default: return 0;
            }
        default:
            return 0;
    }
}
