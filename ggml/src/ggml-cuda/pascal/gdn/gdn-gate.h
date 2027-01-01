#pragma once

// Alex_C.T Pascal fork, D5 category "gdn": host-side gate of the chunked GDN scan (local patch 0049 v8), split out of
// gdn-chunked.cuh so that tests/pascal/gdn/test-gdn-gate.cpp can check it without a GPU.
//
// The scan runs one 512-thread block per SM, 2 blocks per head and sequence, and wins only while its grid fits one
// resident wave (nblk <= 2*nsm, already read from the device). The floor was 16 blocks, measured on a 20-SM P5000 (4 heads
// under-fill the GPU): it is now 4/5 of the SM count, which is exactly 16 at 20 SMs and 24 at 30 (P6000).

#include <cstdint>

// Alex_C.T 0222; -DPASCAL_BUILD_OFF_0222 keeps the floor at 16 blocks on every card, as before
static inline int64_t alex_c_t_gdn_scan_min_blocks(int nsm) {
#ifdef PASCAL_BUILD_OFF_0222
    (void) nsm;
    return 16;
#else
    return (4*(int64_t) nsm + 4) / 5;   // 20 -> 16, 30 -> 24, rounded up
#endif
}

static inline bool alex_c_t_gdn_scan_grid_ok(int64_t nblk, int nsm) {
    return nblk >= alex_c_t_gdn_scan_min_blocks(nsm) && nblk <= 2*(int64_t) nsm;
}

// Alex_C.T: the grid of the opt-in step kernel (alex-c-t-gdn-cols.cuh, GGML_CUDA_PASCAL_GDN=sm-cols). One warp runs 8 of the 128
// state columns of a value head, so a head is 16 warps. All blocks of one launch have the same number of warps.
constexpr int ALEX_C_T_GDN_COLS_PER_WARP  = 8;
constexpr int ALEX_C_T_GDN_WARPS_PER_HEAD = 128/ALEX_C_T_GDN_COLS_PER_WARP;

// Generation: one token or a few drafted ones. Longer batches keep the kernels tuned for prefill.
static inline bool alex_c_t_gdn_cols_ok(int64_t S_v, int64_t n_tokens) {
    return S_v == 128 && n_tokens >= 1 && n_tokens <= 32;
}

// warps on the busiest SM when the blocks are dealt out evenly
static inline int64_t alex_c_t_gdn_cols_busiest(int64_t heads, int nsm, int warps) {
    const int64_t nblk = heads*(ALEX_C_T_GDN_WARPS_PER_HEAD/warps);
    return (nblk + nsm - 1)/nsm*warps;
}

// The most warps per block (4, 2 or 1) that leave the busiest SM with no more work than single-warp blocks would.
static inline int alex_c_t_gdn_cols_block_warps(int64_t heads, int nsm) {
    for (int warps = 4; warps > 1; warps /= 2) {
        if (alex_c_t_gdn_cols_busiest(heads, nsm, warps) <= alex_c_t_gdn_cols_busiest(heads, nsm, 1)) {
            return warps;
        }
    }
    return 1;
}

// Auto-mode gate on sm_61: use sm-cols when heads fill at least half the SMs and fit within 32 warps/SM (1 resident wave).
static inline bool alex_c_t_gdn_cols_auto_ok(int64_t heads, int nsm) {
    return heads * 2 >= nsm && (heads * ALEX_C_T_GDN_WARPS_PER_HEAD + nsm - 1) / nsm <= 32;
}
