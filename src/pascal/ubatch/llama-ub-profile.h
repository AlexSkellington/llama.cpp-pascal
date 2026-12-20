#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

struct llama_ub_speed_row {
    uint64_t kv_upto;
    uint32_t ub;
};

// The model part of a table key: GGUF general.name, or the model file's name when the GGUF has none. Whitespace and '|'
// become '_' so the key stays one field of the table line. tests/pascal/ubatch/ub_calibrate.py applies the same rule.
inline std::string llama_ub_profile_model(const std::string & general_name, const std::string & file_name) {
    std::string m = general_name;
    if (m.empty() || m == "n/a") {
        const size_t slash = file_name.find_last_of("/\\");
        m = slash == std::string::npos ? file_name : file_name.substr(slash + 1);
    }
    for (char & c : m) {
        if (c == '|' || c == ' ' || c == '\t' || c == '\n' || c == '\r') {
            c = '_';
        }
    }
    return m;
}

// One name fragment per selected device in split order. A dual-card table
// must never match a single card or a four-card run of the same GPU type.
inline bool llama_ub_profile_gpus_match(const std::string & key, const std::vector<std::string> & devices) {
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

// A table key is "<model>|<gpu+gpu...>" (either part may be *), or * alone for any model on any GPUs. Speeds differ by
// model as much as by GPU set (Qwen4 is fastest near 1920 at shallow depth where Qwen3.8 saturates at 1024), so a key
// must name both: a key without '|' (the first table format) never matches, and the model part must equal the model.
inline bool llama_ub_profile_matches(const std::string & key, const std::string & model,
        const std::vector<std::string> & devices) {
    if (key == "*") {
        return true;
    }
    const size_t bar = key.find('|');
    if (bar == std::string::npos) {
        return false;
    }
    const std::string km = key.substr(0, bar);
    if (km.empty() || (km != "*" && km != model)) {
        return false;
    }
    return llama_ub_profile_gpus_match(key.substr(bar + 1), devices);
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
