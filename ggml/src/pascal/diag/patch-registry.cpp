// Alex_C.T Pascal fork, category "diag": the patch registry, see ggml-pascal.h.
#include "ggml-pascal.h"
#include "ggml-pascal-host-modes.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>

struct ggml_pascal_patch {
    std::string           id;
    std::atomic<int>      state { -1 }; // -1 not asked, 0 off, 1 on
    std::atomic<uint64_t> fired { 0 };
    std::mutex            mutex;        // guards modes and skips
    std::map<std::string, uint64_t> skipped;
    std::string mode;
    std::map<std::string, uint64_t> fired_by_mode;
};

// never freed: other static objects may still count while the process ends
static std::mutex & registry_mutex() {
    static std::mutex * m = new std::mutex;
    return *m;
}

static std::map<std::string, ggml_pascal_patch *> & registry() {
    static auto * r = new std::map<std::string, ggml_pascal_patch *>;
    return *r;
}

static bool listed(const char * v, const std::string & id) {
    return v != nullptr && ("," + std::string(v) + ",").find("," + id + ",") != std::string::npos;
}

static void print_report() {
    std::string buf(ggml_pascal_patch_report(nullptr, 0) + 1, '\0');
    ggml_pascal_patch_report(&buf[0], buf.size());
    fprintf(stderr, "pascal patches: %s\n", buf.c_str());
}

struct ggml_pascal_patch * ggml_pascal_patch_get(const char * id) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    if (registry().empty()) {
        const char * v = getenv("LLAMA_PASCAL_REPORT");
        if (v != nullptr && atoi(v) != 0) {
            atexit(print_report);
        }
    }
    ggml_pascal_patch *& p = registry()[id];
    if (p == nullptr) {
        p = new ggml_pascal_patch;
        p->id = id;
    }
    return p;
}

bool ggml_pascal_patch_enabled(struct ggml_pascal_patch * patch, bool def) {
    const bool on = !listed(getenv("LLAMA_PASCAL_OFF"), patch->id) && (def || listed(getenv("LLAMA_PASCAL_ON"), patch->id));
    patch->state = on;
    return on;
}

void ggml_pascal_patch_fired(struct ggml_pascal_patch * patch) {
    patch->fired.fetch_add(1, std::memory_order_relaxed);
}

void ggml_pascal_patch_skipped(struct ggml_pascal_patch * patch, const char * reason) {
    std::lock_guard<std::mutex> lock(patch->mutex);
    patch->skipped[reason]++;
}

const char * ggml_pascal_patch_mode(struct ggml_pascal_patch * patch, const char * mode) {
    if (mode == nullptr || *mode == '\0' || listed(getenv("LLAMA_PASCAL_OFF"), patch->id)) {
        mode = "off";
    }
    std::lock_guard<std::mutex> lock(patch->mutex);
    patch->mode = mode;
    patch->state = std::strcmp(mode, "off") != 0;
    return mode;
}

void ggml_pascal_patch_fired_mode(struct ggml_pascal_patch * patch, const char * mode) {
    std::lock_guard<std::mutex> lock(patch->mutex);
    patch->fired_by_mode[mode]++;
    patch->fired.fetch_add(1, std::memory_order_relaxed);
}

static void append_json_string(std::string & out, const std::string & value) {
    out += '"';
    for (const unsigned char ch : value) {
        if (ch == '\\' || ch == '"') {
            out += '\\';
            out += char(ch);
        } else if (ch < 0x20) {
            constexpr char hex[] = "0123456789abcdef";
            out += "\\u00";
            out += hex[ch >> 4];
            out += hex[ch & 0xf];
        } else {
            out += char(ch);
        }
    }
    out += '"';
}

static void append_counts(std::string & out, const std::map<std::string, uint64_t> & counts) {
    out += '{';
    bool first = true;
    for (const auto & entry : counts) {
        if (!first) {
            out += ", ";
        }
        append_json_string(out, entry.first);
        out += ": " + std::to_string(entry.second);
        first = false;
    }
    out += '}';
}

size_t ggml_pascal_patch_report(char * buf, size_t size) {
    // Include host mode selections even when the workload never qualified for their paths.
    ggml_pascal_fit_planning_on();
    ggml_pascal_fit_kv_pool_on();
    ggml_pascal_fit_decode_on();
    ggml_pascal_meta_placement_on();
    ggml_pascal_meta_scheduling_on();
    ggml_pascal_meta_memory_on();
    ggml_pascal_meta_transfer_on();
    ggml_pascal_spec_model_on();
    ggml_pascal_spec_execution_on();
    ggml_pascal_spec_policy_on();
    ggml_pascal_server_cache_on();
    ggml_pascal_server_requests_on();
    ggml_pascal_diag_tracing_on();
    ggml_pascal_diag_state_on();
    ggml_pascal_load_model_on();
    ggml_pascal_mtmd_projector_on();

    std::lock_guard<std::mutex> lock(registry_mutex());
    std::string out = "{";
    for (const auto & it : registry()) {
        ggml_pascal_patch & p = *it.second;
        std::lock_guard<std::mutex> plock(p.mutex);
        if (out.size() > 1) {
            out += ", ";
        }
        append_json_string(out, p.id);
        out += p.state == 0 ? ": {\"on\": false" : ": {\"on\": true";
        out += ", \"fired\": " + std::to_string(p.fired.load()) + ", \"skipped\": ";
        append_counts(out, p.skipped);
        if (!p.mode.empty() || !p.fired_by_mode.empty()) {
            out += ", \"mode\": ";
            append_json_string(out, p.mode);
            out += ", \"fired_by_mode\": ";
            append_counts(out, p.fired_by_mode);
        }
        out += '}';
    }
    out += "}";
    if (size > 0) {
        const size_t n = out.size() < size - 1 ? out.size() : size - 1;
        memcpy(buf, out.data(), n);
        buf[n] = '\0';
    }
    return out.size();
}
