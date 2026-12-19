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
