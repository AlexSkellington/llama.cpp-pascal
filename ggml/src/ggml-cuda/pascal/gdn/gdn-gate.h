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
