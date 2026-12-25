// Alex_C.T P6000 audit: the chunked GDN scan's grid gate keeps today's P5000 choice at 20 SMs exactly, and this prints
// what it chooses at 30 SMs (P6000). No GPU.

#include "../../../ggml/src/ggml-cuda/pascal/gdn/gdn-gate.h"

#include <cstdio>
#include <initializer_list>

int main() {
    int fails = 0;
    for (int64_t nblk = 0; nblk <= 200; ++nblk) {
        const bool before = !(nblk < 16 || nblk > 2*20);   // the P5000 rule as it was written
        if (alex_c_t_gdn_scan_grid_ok(nblk, 20) != before) {
            fprintf(stderr, "FAIL: 20 SMs, %lld blocks: %d, was %d\n", (long long) nblk, alex_c_t_gdn_scan_grid_ok(nblk, 20), before);
            ++fails;
        }
    }
    for (int nsm : {20, 30}) {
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
    return fails ? 1 : 0;
}
