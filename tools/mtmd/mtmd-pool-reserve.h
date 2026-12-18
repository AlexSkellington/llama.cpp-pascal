#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

// Per-device planning estimate for split Qwen-VL. The graph grows roughly
// linearly with patches under flash attention. Allow one full FP32 FFN
// activation for transient CUDA conversions outside the scheduler arena.
// No change to the image itself, projector warmup, or inference kernels.
inline size_t mtmd_pool_image_reserve(size_t graph, int warm_side, int max_pixels, int patch, int n_ff) {
    const int64_t warm = int64_t(warm_side) * warm_side;
    if (warm_side <= 0 || max_pixels <= warm || patch <= 0 || n_ff <= 0) {
        return 0;
    }
    const double growth = double(graph) * (max_pixels - warm) / warm;
    const double scratch = double(max_pixels) * n_ff * sizeof(float) / (int64_t(patch) * patch);
    const size_t granularity = 32u * 1024 * 1024;
    const double units = std::ceil((growth + scratch) / granularity);
    if (units > (SIZE_MAX - graph) / granularity) {
        throw std::overflow_error("image memory estimate overflow");
    }
    return size_t(units) * granularity;
}
