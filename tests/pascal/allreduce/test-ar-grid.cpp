// Alex_C.T: block counts of the direct all-reduces by SM count (GGML_CUDA_LP0029_BLOCKS=sm, GGML_CUDA_LP0077_BLOCKS=sm). No GPU.

#include "../../../ggml/src/ggml-cuda/pascal/allreduce/alex-c-t-ar-grid.h"

#include <cstdio>

static int fails = 0;

static void check(bool ok, const char * what, int nsm, long long n) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s (%d SMs, %lld)\n", what, nsm, n);
        ++fails;
    }
}

// passes of 256 threads that the busiest SM runs, blocks handed out evenly
static int busiest(int blocks, int per, int nsm) {
    return ((blocks + nsm - 1)/nsm)*((per + 255)/256);
}

int main() {
    const int cards[] = { 30, 20, 14, 10, 8 };

    for (int nsm = 1; nsm <= 30; ++nsm) {
        for (int n = 1; n <= 8192; ++n) { // float4 units up to 32768 values
            const Alex_C_T_ar_grid g = Alex_C_T_ar_small_grid(n, nsm);
            const int old_per = (n + 7)/8;
            check(g.blocks >= 1 && g.blocks <= Alex_C_T_ar_small_max && g.blocks <= std::max(nsm, 8), "small: block count", nsm, n);
            check(g.per % 32 == 0, "small: whole warps", nsm, n);
            check((long long) g.blocks*g.per >= n && (long long) (g.blocks - 1)*g.per < n, "small: every value once, no idle block", nsm, n);
            check(nsm < 8 || busiest(g.blocks, g.per, nsm) <= busiest(8, old_per, nsm), "small: not more passes than 8 blocks", nsm, n);
        }
    }
    for (int nsm : cards) {
        const int b = Alex_C_T_ar_large_blocks(nsm, 0);
        check(b % nsm == 0 && b >= 20 && b <= Alex_C_T_ar_large_max, "large: same count on every SM", nsm, b);
        for (int rows = 64; rows <= 12288; rows += 64) { // rows of 512 values, a pass takes 8
            const int per_old = (rows + 19)/20, per_new = (rows + b - 1)/b;
            check(((b + nsm - 1)/nsm)*per_new <= ((20 + nsm - 1)/nsm)*per_old, "large: not more rows on the busiest SM than 20 blocks", nsm, rows);
        }
    }
    check(Alex_C_T_ar_large_blocks(20, 0) == 20, "large: 20 SMs keep 20 blocks", 20, 20);
    check(Alex_C_T_ar_large_blocks(30, 2) == 60 && Alex_C_T_ar_large_blocks(30, 9) == 60, "large: sm:N stays within the flags", 30, 60);

    int per_sm = -1;
    check( Alex_C_T_ar_blocks_by_sm("sm",   per_sm) && per_sm == 0, "parse sm", 0, per_sm);
    check( Alex_C_T_ar_blocks_by_sm("sm:2", per_sm) && per_sm == 2, "parse sm:2", 0, per_sm);
    for (const char * bad : { "", "20", "sm:", "sm:0", "sm:x", "sm:2x", "smx" }) {
        check(!Alex_C_T_ar_blocks_by_sm(bad, per_sm), bad, 0, 0);
    }
    check(!Alex_C_T_ar_blocks_by_sm(nullptr, per_sm), "parse unset", 0, 0);

    printf("FP32, blocks (passes per block), today 8 blocks\nvalues   today ");
    for (int nsm : cards) { printf(" %2d SMs  ", nsm); }
    printf("\n");
    for (int ne : { 2048, 4096, 8192, 12288, 16384, 24576, 32256 }) {
        printf("%6d   8 (%d)  ", ne, (ne/4/8 + 255)/256);
        for (int nsm : cards) {
            const Alex_C_T_ar_grid g = Alex_C_T_ar_small_grid(ne/4, nsm);
            printf(" %2d (%d)  ", g.blocks, (g.per + 255)/256);
        }
        printf("\n");
    }
    printf("quantized, blocks: today 20, by SM count");
    for (int nsm : cards) { printf(" %d", Alex_C_T_ar_large_blocks(nsm, 0)); }
    printf("\n%s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
