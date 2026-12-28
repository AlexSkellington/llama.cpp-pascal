// Alex_C.T: the recorder of GGML_CUDA_KERNEL_REPORT, see kernel-report.h
#include "kernel-report.h"
#include "ggml-backend.h"

#include <chrono>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#elif defined(__wasm__)
static int getpid() { return 0; }   // WebAssembly has no process numbers
#else
#include <unistd.h>
#endif

struct kernel_report {
    std::string path;
    std::mutex mutex;
    std::map<std::string, uint64_t> rows;   // "where, op, part, format, kernel" -> launches
    bool changed = false;
    std::chrono::steady_clock::time_point written;

    void write() {   // the caller holds the mutex
        if (!changed) {
            return;
        }
        if (FILE * f = fopen(path.c_str(), "w")) {
            fprintf(f, "launches\twhere\top\tpart\tformat\tkernel\n");
            for (const auto & r : rows) {
                fprintf(f, "%llu\t%s\n", (unsigned long long) r.second, r.first.c_str());
            }
            fclose(f);
        }
        changed = false;
        written = std::chrono::steady_clock::now();
    }
};

// never freed: kernels are launched and registered outside main too
static kernel_report * report() {
    static kernel_report * const r = [] {
        const char * e = getenv("GGML_CUDA_KERNEL_REPORT");
        if (e == nullptr || *e == 0) {
            return (kernel_report *) nullptr;
        }
        auto * k = new kernel_report;
        k->path = std::string(e) + "." + std::to_string((long long) getpid());
        atexit([] {
            std::lock_guard<std::mutex> lock(report()->mutex);
            report()->write();
        });
        return k;
    }();
    return r;
}

static thread_local const ggml_tensor * cur_node   = nullptr;
static thread_local int                 cur_device = -1;

bool ggml_kernel_report_on(void) {
    static const bool on = report() != nullptr;
    return on;
}

void ggml_kernel_report_node(int device, const ggml_tensor * node) {
    cur_device = device;
    cur_node   = node;
}

// "blk.12.attn_q.weight" and "norm-12" are the same part in every layer
static std::string part_name(const char * name) {
    std::string out;
    for (const char * c = name; *c; ++c) {
        const bool digit = isdigit((unsigned char) *c) != 0;
        if (digit && !out.empty() && (out.back() == '.' || out.back() == '-')) {
            out += 'N';
        } else if (!(digit && !out.empty() && out.back() == 'N' && c > name && isdigit((unsigned char) c[-1]))) {
            out += *c == '\t' ? ' ' : *c;
        }
    }
    return out.empty() ? "-" : out;
}

void ggml_kernel_report_add(const char * kernel) {
    kernel_report * r = report();
    if (r == nullptr) {
        return;
    }
    const ggml_tensor * node = cur_node;
    const ggml_tensor * part = node;
    for (int s = 0; node != nullptr && s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * w = node->src[s];
        if (w != nullptr && w->buffer != nullptr && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            part = w;
            break;
        }
    }
    std::string row = kernel == nullptr ? "processor" : "card " + std::to_string(cur_device);
    row += std::string("\t") + (node ? ggml_op_desc(node) : "-") + "\t" + (part ? part_name(part->name) : "outside the graph") + "\t" +
        (part ? ggml_type_name(part->type) : "-") + "\t" + (kernel ? kernel : "-");

    std::lock_guard<std::mutex> lock(r->mutex);
    r->changed = ++r->rows[row] == 1 || r->changed;
    if (r->changed && std::chrono::steady_clock::now() - r->written > std::chrono::seconds(5)) {
        r->write();
    }
}
