#pragma once

// local patch 0187f: the decode slot reservation (0187/0188) as a pure function, so its rule can be tested without GPUs.

#include <cstddef>
#include <cstdint>
#include <vector>

// Do decode slots of these per-backend sizes fit? A host backend, or a size of at most 1 byte, never limits.
//   budget:   LLAMA_LP0187_MIB, the most one backend may reserve. Ignored when fixed: the auto-fit sized the KV with the
//             whole reservation counted, so the reservation is kept and the KV is what shrinks. Without fixed the budget
//             drops the reservation once the decode graphs outgrow it at a large KV, and those shapes then allocate
//             mid-session (the 12-08 test box 1 crashes, and test box 2 at 606,208 cells in the issue 62 review).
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

// Is the reservation fixed? The auto-fit always fixes it (it sized the KV with the slots counted). Without the auto-fit
// (a fixed ctx-size) it is fixed too unless LLAMA_LP0187_FIXED=0: the old budget rule dropped the slots at a large KV and
// built those shapes mid-session (local patch 0187f, D4 of the issue 62 review).
inline bool llama_decode_reserve_fixed(bool auto_fit, const char * env_fixed) {
    if (auto_fit) {
        return true;
    }
    return !(env_fixed && env_fixed[0] == '0' && env_fixed[1] == '\0');
}

// The largest part of the reservation on one device backend that was not reserved (0 = all reserved). This is what a
// decode may still allocate mid-session; context creation warns about it, or fails under LLAMA_LP0187_STRICT=1.
inline size_t llama_decode_reserve_short_max(const std::vector<size_t> & short_sz, const std::vector<bool> & host) {
    size_t m = 0;
    for (size_t i = 0; i < short_sz.size(); ++i) {
        if (!(i < host.size() && host[i]) && short_sz[i] > m) {
            m = short_sz[i];
        }
    }
    return m;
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
