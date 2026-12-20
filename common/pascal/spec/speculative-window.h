#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

// The preset and the legacy environment variable must resolve identically
// for draft allocation and catch-up. Zero explicitly disables both.
inline int32_t common_mtp_window(int32_t preset, const char * legacy) {
    if (preset >= 0) {
        return preset;
    }
    if (!legacy) {
        return 0;
    }
    char * end = nullptr;
    const long value = std::strtol(legacy, &end, 10);
    if (end == legacy || *end != '\0' || value <= 0 || value > INT32_MAX / 2) {
        return 0;
    }
    return std::max<int32_t>(int32_t(value), 256);
}

// The probe and the live draft need the same absolute-position cache size.
// Only apply to an independent, single-head MTP cache. Shared KV needs the
// full context. The caller checks that after creating the draft context.
inline uint32_t common_mtp_fit_cells(uint32_t full, int32_t window, uint32_t n_seq, uint32_t n_batch, const char * fit) {
    if (window <= 0 || (fit && atoi(fit) == 0)) {
        return full;
    }
    const uint64_t per_seq = uint64_t(window) + window/4 + n_batch + 1024;
    n_seq = std::max<uint32_t>(1, n_seq);
    if (per_seq > full/n_seq) {
        return full;
    }
    const uint64_t padded = (per_seq*n_seq + 255) & ~uint64_t(255);
    return uint32_t(std::min<uint64_t>(full, padded));
}
