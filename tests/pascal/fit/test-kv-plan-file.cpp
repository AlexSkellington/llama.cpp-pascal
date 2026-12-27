// Alex_C_T 0213 / 0203: the stored kv-plan file and when a start may reuse it. No model or GPU needed.
#include "../../../common/pascal/fit/common-kv-plan-file.h"

#include <chrono>
#include <cstdio>

static int failures = 0;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #cond); ++failures; } } while (0)

namespace fs = std::filesystem;

static const int64_t MiB = 1024*1024;

static kvp_cache_entry entry(uint64_t n_ctx, std::vector<int64_t> free_mib) {
    kvp_cache_entry e;
    e.n_ctx    = n_ctx;
    e.capacity = n_ctx + 1000;
    e.plan_ms  = 12345;
    for (int64_t f : free_mib) {
        e.free0.push_back(f*MiB);
    }
    return e;
}

// the decision for free memory in MiB, with a fit target of 1024 MiB per GPU
static kvp_reuse reuse(const kvp_cache_entry & e, std::vector<int64_t> now_mib, bool can_grow = true, size_t * j_dev = nullptr) {
    std::vector<int64_t> now, budget;
    for (int64_t f : now_mib) {
        now.push_back(f*MiB);
    }
    for (size_t j = 0; j < now.size(); ++j) {
        budget.push_back(j < e.free0.size() ? e.free0[j] - 1024*MiB : 0);
    }
    size_t j = 0;
    const kvp_reuse r = kvp_entry_reuse(e, now, budget, can_grow, j);
    if (j_dev) {
        *j_dev = j;
    }
    return r;
}

static void test_reuse() {
    // 9216 MiB free, 8192 MiB to spend: the limit is 512 MiB
    const kvp_cache_entry e = entry(100096, { 9216, 9216 });
    size_t j = 9;
    CHECK(reuse(e, { 9216, 9216 }) == KVP_REUSE);
    CHECK(reuse(e, { 9152, 9152 }) == KVP_REUSE);                       // 64 MiB less: the headroom of the plan
    CHECK(reuse(e, { 9216, 9151 }, true, &j) == KVP_LESS_FREE && j == 1);
    CHECK(reuse(e, { 9728, 9728 }) == KVP_REUSE);                       // drift
    CHECK(reuse(e, { 9729, 9216 }, true, &j) == KVP_MORE_FREE && j == 0);
    CHECK(reuse(e, { 9216, 9729 }, true, &j) == KVP_MORE_FREE && j == 1);
    CHECK(reuse(e, { 20000, 9000 }, true, &j) == KVP_LESS_FREE && j == 1);   // less on one GPU is the stronger reason

    // more memory cannot change the plan (trained maximum, or 0203 is off); less memory still counts
    CHECK(reuse(e, { 20000, 20000 }, false) == KVP_REUSE);
    CHECK(reuse(e, { 20000, 9000 }, false) == KVP_LESS_FREE);

    // a small budget: the limit never goes below 256 MiB, also when the plan had less free than the fit target
    CHECK(reuse(entry(4096, { 1536 }), { 1792 }) == KVP_REUSE);
    CHECK(reuse(entry(4096, { 1536 }), { 1793 }) == KVP_MORE_FREE);
    CHECK(reuse(entry(4096, {  512 }), {  768 }) == KVP_REUSE);
    CHECK(reuse(entry(4096, {  512 }), {  769 }) == KVP_MORE_FREE);

    // no value, or not one for every GPU
    CHECK(reuse(entry(4096, {}), { 9216, 9216 }) == KVP_LESS_FREE);
    CHECK(reuse(entry(4096, { 9216 }), { 9216, 9216 }) == KVP_LESS_FREE);
}

// starts of one setup, as common_kv_plan uses the file: reuse the entry or plan with the free memory of this start
static void test_starts(const fs::path & dir) {
    const fs::path file = dir / "starts.kvplan";
    const std::string key = "setup\n";
    int plans = 0;
    auto start = [&](int64_t free_mib) {
        kvp_cache_entry e;
        if (!kvp_entry_load(file, key, e) || reuse(e, { free_mib, free_mib }) != KVP_REUSE) {
            ++plans;
            e = entry(uint64_t(free_mib - 1024) * 128, { free_mib, free_mib });
            CHECK(kvp_entry_store(file, key, e));
        }
        return e.n_ctx;
    };
    const uint64_t full = start(18000);
    CHECK(plans == 1 && start(18000) == full && start(17950) == full && start(18200) == full && plans == 1);
    const uint64_t pressed = start(1464);     // another program holds the memory
    CHECK(plans == 2 && pressed < full && start(1464) == pressed && plans == 2);
    CHECK(start(18000) == full && plans == 3);  // it is gone: the small plan is not used again
    CHECK(start(18000) == full && plans == 3);
}

static void test_file(const fs::path & dir) {
    const fs::path file = dir / "sub" / "a.kvplan";
    const std::string key = "model=x\nenv=LLAMA_X=1\n";
    const kvp_cache_entry e = entry(2192384, { 23000, 22000 });
    kvp_cache_entry r;
    CHECK(!kvp_entry_load(file, key, r));
    CHECK(kvp_entry_store(file, key, e));
    CHECK(kvp_entry_load(file, key, r));
    CHECK(r.n_ctx == e.n_ctx && r.capacity == e.capacity && r.plan_ms == e.plan_ms && r.free0 == e.free0);
    CHECK(!kvp_entry_load(file, "model=y\nenv=LLAMA_X=1\n", r));
    CHECK(!kvp_entry_load(file, key + "more", r));

    fs::resize_file(file, fs::file_size(file) - 1);
    CHECK(!kvp_entry_load(file, key, r));

    // the marker of a start that never got ready
    CHECK(kvp_entry_trust(file));
    CHECK(!kvp_entry_trust(file));
    kvp_entry_started(file);
    CHECK(kvp_entry_trust(file));
}

int main() {
    const fs::path dir = fs::temp_directory_path() / ("test-kv-plan-file-" + std::to_string((long long) fs::file_time_type::clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    test_reuse();
    test_starts(dir);
    test_file(dir);

    CHECK(kvp_entry_paths("/m/a.gguf", "/c", false, "h").size() == 2);
    CHECK(kvp_entry_paths("/m/a.gguf", "/c", true, "h").size() == 1);

    // only the newest entries of this model are kept
    const std::string model = (dir / "m.gguf").string();
    for (int i = 0; i < 6; ++i) {
        const fs::path p = kvp_entry_paths(model, dir, false, "000000000000000" + std::to_string(i))[0];
        CHECK(kvp_entry_store(p, "k", entry(256, { 1 })));
        fs::last_write_time(p, fs::file_time_type::clock::now() - std::chrono::hours(10 - i));
    }
    kvp_entry_prune(model, 4);
    kvp_cache_entry r;
    for (int i = 0; i < 6; ++i) {
        CHECK(kvp_entry_load(kvp_entry_paths(model, dir, false, "000000000000000" + std::to_string(i))[0], "k", r) == (i >= 2));
    }

    std::error_code ec;
    fs::remove_all(dir, ec);
    printf("%s\n", failures ? "FAIL" : "OK");
    return failures ? 1 : 0;
}
