#pragma once

// local patch 0187f: the decode slot reservation (0187/0188) as a pure function, so its rule can be tested without GPUs.

#include <cstddef>
#include <cstdint>
#include <vector>

// Do decode slots of these per-backend sizes fit? A host backend, or a size of at most 1 byte, never limits.
//   budget:   LLAMA_LP0187_MIB, the most one backend may reserve. Ignored when fixed: the auto-fit sized the KV with the
//             whole reservation counted, so the reservation is kept and the KV is what shrinks. Without fixed the budget
//             drops the reservation once the decode graphs outgrow it at a large KV, and those shapes then allocate
//             mid-session (the 12-08 Hub crashes, and TBS at 606,208 cells in the issue 62 review).
//   keep:     LLAMA_LP0187_KEEP_MIB, free device memory left after the reservation.
//   gpu_free: the smallest free memory of the GPUs (SIZE_MAX = not checked, e.g. sizing without allocation).
inline bool llama_decode_reserve_fits(const std::vector<size_t> & sz, const std::vector<bool> & host, size_t budget,
        size_t keep, size_t gpu_free, bool fixed) {
    for (size_t i = 0; i < sz.size(); ++i) {
        if ((i < host.size() && host[i]) || sz[i] <= 1) {
            continue;
        }
        if (!fixed && sz[i] > budget) {
            return false;
        }
        if (gpu_free != SIZE_MAX && sz[i] + keep > gpu_free) {
            return false;
        }
    }
    return true;
}

// Per backend: what the full reservation needs (want) and what was reserved (got); the shortfall is built on demand
// during decoding, so the auto-fit counts it as used. want - shortfall = got, so the reserve counted by the fit is
// want whatever was reserved, and it never shrinks when the KV grows.
inline std::vector<size_t> llama_decode_reserve_short(const std::vector<size_t> & want, const std::vector<size_t> & got) {
    std::vector<size_t> s(want.size(), 0);
    for (size_t i = 0; i < want.size(); ++i) {
        const size_t g = i < got.size() ? got[i] : 0;
        s[i] = want[i] > g ? want[i] - g : 0;
    }
    return s;
}
