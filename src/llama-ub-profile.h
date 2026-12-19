#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

struct llama_ub_speed_row {
    uint64_t kv_upto;
    uint32_t ub;
};

// One name fragment per selected device in split order. A dual-card table
// must never match a single card or a four-card run of the same GPU type.
inline bool llama_ub_profile_matches(const std::string & key, const std::vector<std::string> & devices) {
    if (key == "*") {
        return true;
    }
    size_t begin = 0;
    for (size_t i = 0; i < devices.size(); ++i) {
        const size_t end = key.find('+', begin);
        const std::string part = key.substr(begin, end - begin);
        if (part.empty() || devices[i].find(part) == std::string::npos) {
            return false;
        }
        if (end == std::string::npos) {
            return i + 1 == devices.size();
        }
        begin = end + 1;
    }
    return false;
}

// The normal memory frontier samples every half-reserve. Probe calibrated
// widths too, since e.g. 1024 is absent from a 320 + 160*k ladder.
inline std::vector<uint32_t> llama_ub_candidates(uint32_t reserve, uint32_t limit,
        const std::vector<llama_ub_speed_row> & rows) {
    const uint32_t step = std::max(64u, reserve / 2);
    std::vector<uint32_t> result;
    for (uint64_t ub = uint64_t(reserve) + step; ub < limit; ub += step) {
        result.push_back(uint32_t(ub));
    }
    result.push_back(limit);
    for (const auto & row : rows) {
        if (row.ub > reserve && row.ub < limit) {
            result.push_back(row.ub);
        }
    }
    if (!rows.empty()) {
        std::sort(result.begin(), result.end());
        result.erase(std::unique(result.begin(), result.end()), result.end());
    }
    return result;
}

// The position of the caller can be much shorter than the live unified
// cache. An unknown physical bound does not identify a calibrated depth.
inline uint32_t llama_ub_speed_cap(const std::vector<llama_ub_speed_row> & rows, uint64_t kv_end,
        uint32_t shared_bound = 0) {
    if (shared_bound != UINT32_MAX) {
        kv_end = std::max(kv_end, uint64_t(shared_bound));
    }
    for (const auto & row : rows) {
        if (kv_end <= row.kv_upto) {
            return row.ub;
        }
    }
    return 0;
}
