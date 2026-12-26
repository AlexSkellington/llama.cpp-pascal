// Alex_C.T 0213: the stored kv-plan as a file next to the model: <model>.gguf.<hash>.kvplan. Plain text: the plan on the
// first line, then the full key (model, GPUs, driver, runtime, settings) it is valid for. No llama.cpp types in here, so
// tests/pascal/fit/test-kv-plan-file.cpp can check it without a model.
#pragma once
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

struct kvp_cache_entry {
    uint64_t n_ctx    = 0;
    uint64_t capacity = 0;
    int64_t  plan_ms  = 0;
    std::vector<int64_t> free0;   // free bytes per GPU before the context, when the plan was made
};

// Alex_C_T 0246: does a stored plan still fit the free memory? Less free: the stored size may not fit. Clearly more
// free: the plan was made beside another program and is too small. "Clearly" is 4 times what the planner itself does not
// resolve: its 64 MiB headroom and its search step of 1/64 of the size, so 256 MiB or 1/16 of the memory it could spend.
enum kvp_reuse { KVP_REUSE, KVP_LESS_FREE, KVP_MORE_FREE };

static int64_t kvp_more_free_limit(int64_t budget) {
    return std::max<int64_t>(256*1024*1024, budget / 16);
}

// budget: bytes per GPU the plan could spend on contexts; can_grow: false when more memory cannot change the plan;
// j_dev: the GPU that decided. An entry without the value for every GPU is planned again.
static kvp_reuse kvp_entry_reuse(const kvp_cache_entry & e, const std::vector<int64_t> & free_now, const std::vector<int64_t> & budget, bool can_grow, size_t & j_dev) {
    j_dev = 0;
    if (e.free0.size() != free_now.size()) {
        return KVP_LESS_FREE;
    }
    for (size_t j = 0; j < free_now.size(); ++j) {
        if (free_now[j] < e.free0[j] - 64*1024*1024) {
            j_dev = j;
            return KVP_LESS_FREE;
        }
    }
    for (size_t j = 0; can_grow && j < free_now.size(); ++j) {
        if (free_now[j] - e.free0[j] > kvp_more_free_limit(budget[j])) {
            j_dev = j;
            return KVP_MORE_FREE;
        }
    }
    return KVP_REUSE;
}

// where an entry may live, best place first
static std::vector<std::filesystem::path> kvp_entry_paths(const std::string & model, const std::filesystem::path & cache_dir, bool only_cache_dir, const std::string & hash) {
    std::vector<std::filesystem::path> r;
    if (!only_cache_dir && !model.empty()) {
        r.emplace_back(model + "." + hash + ".kvplan");
    }
    r.push_back(cache_dir / (hash + ".kvplan"));
    return r;
}

static bool kvp_entry_load(const std::filesystem::path & path, const std::string & key, kvp_cache_entry & e) {
    std::ifstream f(path);
    size_t nd = 0, key_len = 0;
    if (!(f >> e.n_ctx >> e.capacity >> e.plan_ms >> nd) || nd > 256) {
        return false;
    }
    e.free0.assign(nd, 0);
    for (size_t j = 0; j < nd; ++j) {
        f >> e.free0[j];
    }
    if (!(f >> key_len) || key_len != key.size()) {
        return false;
    }
    f.get();
    std::string stored(key_len, '\0');
    f.read(stored.data(), (std::streamsize) key_len);
    return f && stored == key && e.n_ctx > 0;   // the full key is stored too: a hash collision is a miss
}

static bool kvp_entry_store(const std::filesystem::path & path, const std::string & key, const kvp_cache_entry & e) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    const std::string tmp = path.string() + ".tmp";
    {
        std::ofstream f(tmp);
        f << e.n_ctx << " " << e.capacity << " " << e.plan_ms << " " << e.free0.size();
        for (auto v : e.free0) {
            f << " " << v;
        }
        f << "\n" << key.size() << "\n" << key;
        f.close();
        if (!f) {
            std::filesystem::remove(tmp, ec);
            return false;
        }
    }
    std::filesystem::rename(tmp, path, ec);   // atomic: a crash never leaves half a file
    return !ec;
}

// a start that trusts the entry leaves a marker until the server is ready. A marker that is already there means the last
// such start never got that far (or another one is still starting): do not trust, verify with a probe
static std::string kvp_entry_marker(const std::filesystem::path & path) { return path.string() + ".starting"; }

static bool kvp_entry_trust(const std::filesystem::path & path) {
    std::error_code ec;
    if (std::filesystem::exists(kvp_entry_marker(path), ec) || ec) {
        return false;
    }
    std::ofstream f(kvp_entry_marker(path));
    f << "1\n";
    f.close();
    return bool(f);   // a read-only folder cannot hold the marker: verify
}

static void kvp_entry_started(const std::filesystem::path & path) {
    std::error_code ec;
    std::filesystem::remove(kvp_entry_marker(path), ec);
}

// keep the newest entries of this model: every new runtime or setting makes a new one
static void kvp_entry_prune(const std::string & model, size_t keep) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path m(model);
    const std::string head = m.filename().string() + ".", tail = ".kvplan";
    std::vector<std::pair<fs::file_time_type, fs::path>> found;
    for (const auto & d : fs::directory_iterator(m.has_parent_path() ? m.parent_path() : fs::path("."), ec)) {
        const std::string n = d.path().filename().string();
        if (n.size() == head.size() + 16 + tail.size() && n.compare(0, head.size(), head) == 0 && n.compare(n.size() - tail.size(), tail.size(), tail) == 0) {
            found.emplace_back(fs::last_write_time(d.path(), ec), d.path());
        }
    }
    std::sort(found.rbegin(), found.rend());
    for (size_t i = keep; i < found.size(); ++i) {
        fs::remove(found[i].second, ec);
        fs::remove(kvp_entry_marker(found[i].second), ec);
    }
}
