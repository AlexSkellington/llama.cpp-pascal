#pragma once

#include "../../common-arch.cuh"
#include "../../common-context.cuh"

#include <cstdlib>

// An experimental planner can use half of the reported L2 as a working
// budget. Treat unknown or shared device topology as the existing lane.
static inline size_t ggml_cuda_pascal_l2_budget(const ggml_cuda_device_info::cuda_device_info & dev) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool enabled = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_L2_TUNING");
        return value && value[0] == '1' && value[1] == '\0';
    }();
    if (enabled && dev.cc == GGML_CUDA_CC_DP4A && dev.physical_share_count == 1 && dev.nsm > 0) {
        return dev.l2_bytes/2;
    }
#endif
    (void) dev;
    return 0;
}
