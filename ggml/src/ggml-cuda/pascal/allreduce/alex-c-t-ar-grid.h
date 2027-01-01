#pragma once

// Alex_C.T Pascal fork, category "allreduce": how many blocks the direct all-reduces launch, by SM count (GGML_CUDA_LP0029_BLOCKS=sm and
// GGML_CUDA_LP0077_BLOCKS=sm). Host code only, tests/pascal/allreduce/test-ar-grid.cpp checks it without a GPU.
//
// Both cards must launch the same blocks: block b of one card writes the values that block b of the other card adds. Two unlike cards take the
// smaller of their two counts.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

constexpr int Alex_C_T_ar_threads    = 256; // per block
constexpr int Alex_C_T_ar_small_min  = 8;   // the fixed count of the FP32 reduction
constexpr int Alex_C_T_ar_small_max  = 32;  // flags and counters allocated for it
constexpr int Alex_C_T_ar_large_min  = 20;  // the fixed count of the quantized reduction
constexpr int Alex_C_T_ar_large_max  = 64;  // flags and counters allocated for it

// "sm" or "sm:N" (N blocks per SM): returns true and sets per_sm, 0 without N
static inline bool Alex_C_T_ar_blocks_by_sm(const char * value, int & per_sm) {
    per_sm = 0;
    if (!value || std::strncmp(value, "sm", 2) != 0) {
        return false;
    }
    if (value[2] == ':') {
        char * end = nullptr;
        const long n = std::strtol(value + 3, &end, 10);
        if (end == value + 3 || *end || n < 1 || n > Alex_C_T_ar_large_max) {
            return false;
        }
        per_sm = int(n);
        return true;
    }
    return value[2] == '\0';
}

struct Alex_C_T_ar_grid {
    int blocks;
    int per;    // units (float4 or float) per block
};

// FP32, n = float4 or float units: enough blocks for one pass of 256 threads each, at most one per SM and never fewer than the fixed count asks for.
// A block takes whole warps, so that each store instruction fills 128-byte lines.
static inline Alex_C_T_ar_grid Alex_C_T_ar_small_grid(int n, int nsm) {
    const int most   = std::min(std::max(nsm, Alex_C_T_ar_small_min), Alex_C_T_ar_small_max);
    const int wanted = std::min(std::max((n + Alex_C_T_ar_threads - 1)/Alex_C_T_ar_threads, Alex_C_T_ar_small_min), most);
    const int per    = ((n + wanted - 1)/wanted + 31)/32*32;
    return { (n + per - 1)/per, per };
}

// Quantized: the same number of blocks on every SM. Without per_sm the fewest that reach the fixed count: 30 SMs 30, 20 SMs 20, 14 SMs 28, 10 SMs 20, 8 SMs 24.
static inline int Alex_C_T_ar_large_blocks(int nsm, int per_sm) {
    nsm = std::min(std::max(nsm, 1), Alex_C_T_ar_large_max);
    if (per_sm < 1) {
        per_sm = (Alex_C_T_ar_large_min + nsm - 1)/nsm;
    }
    return nsm*std::min(per_sm, Alex_C_T_ar_large_max/nsm);
}
