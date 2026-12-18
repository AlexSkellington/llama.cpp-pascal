#pragma once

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
