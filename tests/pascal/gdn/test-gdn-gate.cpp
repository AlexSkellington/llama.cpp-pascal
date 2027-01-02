// Alex_C.T P6000 audit: the chunked GDN scan's grid gate keeps today's P5000 choice at 20 SMs exactly, and this prints
// what it chooses at 30 SMs (P6000). Also the grid of the opt-in step kernel (GGML_CUDA_PASCAL_GDN=sm-cols) from 30 to 8 SMs.
// No GPU.

#include "../../../ggml/src/ggml-cuda/pascal/gdn/gdn-gate.h"

#include <cstdio>
#include <initializer_list>

int main() {
    int fails = 0;
    for (int nsm : {30, 20, 14, 10, 8}) {
        for (int64_t nblk = 0; nblk <= 200; ++nblk) {
            const bool want = nblk > (3*(int64_t) nsm) / 2 && nblk <= 2*(int64_t) nsm;
            if (alex_c_t_gdn_scan_grid_ok(nblk, nsm) != want) {
                fprintf(stderr, "FAIL: %d SMs, %lld blocks: %d, want %d\n", nsm, (long long) nblk, alex_c_t_gdn_scan_grid_ok(nblk, nsm), want);
                ++fails;
            }
        }
    }
    // H=16 (32 blocks): seq fits 1 wave on P6000 (128 <= 180) so skip chunked; overflows on P5000 (128 > 120) so use chunked.
    if (alex_c_t_gdn_scan_grid_ok(32, 30) || !alex_c_t_gdn_scan_grid_ok(32, 20) || !alex_c_t_gdn_scan_grid_ok(48, 30)) {
        fprintf(stderr, "FAIL: P5000/P6000 H=16/H=24 wave gate mismatch\n");
        ++fails;
    }
    for (int nsm : {30, 20, 14, 10, 8}) {
        int64_t lo = -1, hi = -1;
        for (int64_t nblk = 0; nblk <= 200; ++nblk) {
            if (alex_c_t_gdn_scan_grid_ok(nblk, nsm)) {
                if (lo < 0) { lo = nblk; }
                hi = nblk;
            }
        }
        printf("%d SMs: chunked GDN scan for %lld..%lld blocks (%lld..%lld value heads x sequences)\n",
               nsm, (long long) lo, (long long) hi, (long long) (lo + 1) / 2, (long long) hi / 2);
    }

    // step kernel: every grid covers all columns, and no SM gets more work than with blocks of one warp
    for (int nsm : {30, 20, 14, 10, 8}) {
        for (int64_t heads = 1; heads <= 256; ++heads) {
            const int     warps = alex_c_t_gdn_cols_block_warps(heads, nsm);
            const int64_t least = (heads*ALEX_C_T_GDN_WARPS_PER_HEAD + nsm - 1)/nsm;
            if (ALEX_C_T_GDN_WARPS_PER_HEAD % warps != 0 || warps*ALEX_C_T_GDN_COLS_PER_WARP > 128 ||
                    alex_c_t_gdn_cols_busiest(heads, nsm, warps) != least) {
                fprintf(stderr, "FAIL: step kernel, %d SMs, %lld heads: %d warps per block\n", nsm, (long long) heads, warps);
                ++fails;
            }
        }
        for (int64_t heads : {16, 24, 32, 48}) {
            const int     warps   = alex_c_t_gdn_cols_block_warps(heads, nsm);
            const int64_t busiest = alex_c_t_gdn_cols_busiest(heads, nsm, warps);
            printf("%d SMs, %lld value heads: %lld blocks of %d warps, %lld warps on the busiest SM, %.0f%% of the SM time used\n",
                   nsm, (long long) heads, (long long) (heads*ALEX_C_T_GDN_WARPS_PER_HEAD/warps), warps, (long long) busiest,
                   100.0*heads*ALEX_C_T_GDN_WARPS_PER_HEAD/(busiest*nsm));
        }
    }
    for (int64_t n_tokens : {0, 1, 5, 32, 33, 256}) {
        if (alex_c_t_gdn_cols_ok(128, n_tokens) != (n_tokens >= 1 && n_tokens <= 32) || alex_c_t_gdn_cols_ok(64, n_tokens)) {
            fprintf(stderr, "FAIL: step kernel gate at %lld tokens\n", (long long) n_tokens);
            ++fails;
        }
    }
    return fails ? 1 : 0;
}
