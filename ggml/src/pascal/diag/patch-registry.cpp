// Alex_C.T Pascal fork, category "diag": the patch registry, see ggml-pascal.h.
#include "ggml-pascal.h"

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
    std::mutex            mutex;        // guards skipped
    std::map<std::string, uint64_t> skipped;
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

static bool listed(const char * env, const std::string & id) {
    const char * v = getenv(env);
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
    const bool on = !listed("LLAMA_PASCAL_OFF", patch->id) && (def || listed("LLAMA_PASCAL_ON", patch->id));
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

size_t ggml_pascal_patch_report(char * buf, size_t size) {
    std::lock_guard<std::mutex> lock(registry_mutex());
    std::string out = "{";
    for (const auto & it : registry()) {
        ggml_pascal_patch & p = *it.second;
        out += (out.size() > 1 ? ", \"" : "\"") + p.id + "\": {\"on\": " + (p.state == 0 ? "false" : "true") +
            ", \"fired\": " + std::to_string(p.fired.load()) + ", \"skipped\": {";
        std::lock_guard<std::mutex> plock(p.mutex);
        bool first = true;
        for (const auto & s : p.skipped) {
            out += (first ? "\"" : ", \"") + s.first + "\": " + std::to_string(s.second);
            first = false;
        }
        out += "}}";
    }
    out += "}";
    if (size > 0) {
        const size_t n = out.size() < size - 1 ? out.size() : size - 1;
        memcpy(buf, out.data(), n);
        buf[n] = '\0';
    }
    return out.size();
}
