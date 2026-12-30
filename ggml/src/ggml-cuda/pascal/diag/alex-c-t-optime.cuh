// Alex_C.T 0218: GGML_CUDA_ALEX_C_T_OPTIME, where the time of a graph compute goes, per device, without a profiler.
// Alex_C.T Pascal fork, D5 category "diag". Fragment of ggml/src/ggml-cuda/ggml-cuda.cu, included after the launch counter (0190).
//
// =1 (step mode): CUDA graphs stay as they are. Per compute, two events on the main stream give the GPU time from the first to the
//    last kernel; the host clock gives the time between the starts of two computes on the same device (one decode step) and the
//    time the host spends enqueueing. Grouped by the number of graph nodes, so decode, draft and verify graphs print apart.
// =2 (op mode): as =1, and an event before every node gives the GPU time per op and shape. CUDA graphs are off in this mode, so
//    every kernel is launched from the host. To keep the host's launch gaps out of the op times, a one-thread kernel holds the
//    stream until the host has enqueued the whole compute (GGML_CUDA_ALEX_C_T_OPTIME_HOLD=0 turns that off). If the compute
//    waits for its own stream (a synchronize inside an op), the hold gives up after GGML_CUDA_ALEX_C_T_OPTIME_HOLD_MS
//    (default 100) and that compute's op times are dropped; the log line counts them.
// Both modes also time the all-reduces between two computes (they run on the same stream, outside the compute), and the
// GPU gaps between the events: after an all-reduce, from a compute to its all-reduce, and between two computes with no
// all-reduce between them (between tokens, or between the main and the draft model). An all-reduce's time includes the
// wait for the other device. In op mode the gaps also hold the time the stream waits for the host to enqueue.
// GGML_CUDA_ALEX_C_T_OPTIME_EVERY (default 200): computes per device between two log lines.
// GGML_CUDA_ALEX_C_T_OPTIME_TOP (default 20): ops printed per log in op mode.
// Events are read once they are done (cudaEventQuery), so the timer adds no synchronization. Off: nothing runs.
// The lines are logged as warnings: llama-server prints ggml's info lines only at a higher verbosity.
#include "ggml-pascal-host-modes.h"
#include <algorithm>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

static int Alex_C_T_optime_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_ALEX_C_T_OPTIME");
        const int    m = e ? atoi(e) : 0;
        return ggml_pascal_diag_tracing_on() && PASCAL_ON("0218", m > 0) ? std::max(1, std::min(2, m)) : 0;
    }();
    return mode;
}

static int Alex_C_T_optime_env(const char * e, int def) {
    const int v = e ? atoi(e) : 0;
    return v > 0 ? v : def;
}

struct Alex_C_T_optime_compute {
    cudaEvent_t a = nullptr, b = nullptr;          // start and end on the main stream
    int64_t     t0_us = 0;                         // host clock at the start
    double      enq_us = 0, wall_us = -1;          // host time in graph_compute, time to the next start (-1: not known yet)
    int         n_nodes = 0;
    bool        graph = false;                     // ran as CUDA graph
    bool        ar    = false;                     // an all-reduce, not a compute
    uint32_t    hold  = 0;                         // op mode: the hold's sequence number (0: no hold)
    std::vector<std::pair<cudaEvent_t, int>> ops;  // op mode: event before each node and the node's key
};

struct Alex_C_T_optime_group { uint64_t n = 0, graphs = 0; double wall = 0, gpu = 0, enq = 0; };

struct Alex_C_T_optime_dev {
    std::mutex                                 m;
    std::vector<cudaEvent_t>                   pool;
    std::deque<Alex_C_T_optime_compute>        pend;
    Alex_C_T_optime_compute                    cur;
    bool                                       in_compute = false;
    std::map<int, Alex_C_T_optime_group>       groups;  // by number of graph nodes
    std::unordered_map<std::string, int>       key_id;
    std::vector<std::string>                   keys;
    std::vector<double>                        key_us;
    std::vector<uint64_t>                      key_n;
    uint64_t                                   n_window = 0;
    cudaEvent_t                                last_b = nullptr;   // end of the last entry read, kept for the next gap
    bool                                       last_ar = false;
    double                                     t_comp = 0, t_ar = 0, t_gap_ar = 0, t_gap_c2ar = 0, t_gap_cc = 0;   // us in this window
    uint64_t                                   n_ar = 0, n_gap_cc = 0, n_hold = 0, n_hold_out = 0;
    unsigned int *                             hold_host = nullptr;   // [0]: released sequence, [1 + seq % 1024]: 1 if timed out
    unsigned int *                             hold_dev  = nullptr;
    uint32_t                                   hold_seq  = 0;
    int64_t                                    t_window = 0;   // host clock at the start of the window
};

static Alex_C_T_optime_dev & Alex_C_T_optime_get(int device) {
    static Alex_C_T_optime_dev devs[GGML_CUDA_MAX_DEVICES];
    return devs[device];
}

static int64_t Alex_C_T_optime_now() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static cudaEvent_t Alex_C_T_optime_event(Alex_C_T_optime_dev & d) {
    if (!d.pool.empty()) {
        cudaEvent_t e = d.pool.back();
        d.pool.pop_back();
        return e;
    }
    cudaEvent_t e;
    CUDA_CHECK(cudaEventCreate(&e));
    return e;
}

static float Alex_C_T_optime_ms(cudaEvent_t x, cudaEvent_t y) {
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, x, y));
    return ms;
}

static void Alex_C_T_optime_log(int device, Alex_C_T_optime_dev & d) {
    const auto & info = ggml_cuda_info().devices[device];
    const int64_t now = Alex_C_T_optime_now();
    GGML_LOG_WARN("Alex_C_T optime: CUDA%d (%d SMs) %llu computes in %.3f s (the meta backend runs several computes per token, one per"
            " part between two all-reduces)\n", device, info.nsm, (unsigned long long) d.n_window, (now - d.t_window)/1e6);
    d.t_window = now;
    {
        const double all = d.t_comp + d.t_ar + d.t_gap_ar + d.t_gap_c2ar + d.t_gap_cc;
        const double pc  = all > 0 ? 100.0/all : 0.0;
        GGML_LOG_WARN("Alex_C_T optime: CUDA%d GPU timeline %.3f ms: computes %.3f ms (%.0f %%), %llu all-reduces %.3f ms (%.0f %%, "
                "%.3f ms each, with the wait for the other device), gaps after an all-reduce %.3f ms (%.0f %%), gaps from a compute "
                "to its all-reduce %.3f ms (%.0f %%), %llu gaps between computes with no all-reduce %.3f ms (%.0f %%, %.3f ms each)\n",
                device, all/1e3, d.t_comp/1e3, d.t_comp*pc, (unsigned long long) d.n_ar, d.t_ar/1e3, d.t_ar*pc,
                d.n_ar ? d.t_ar/d.n_ar/1e3 : 0.0, d.t_gap_ar/1e3, d.t_gap_ar*pc, d.t_gap_c2ar/1e3, d.t_gap_c2ar*pc,
                (unsigned long long) d.n_gap_cc, d.t_gap_cc/1e3, d.t_gap_cc*pc, d.n_gap_cc ? d.t_gap_cc/d.n_gap_cc/1e3 : 0.0);
        if (d.n_hold > 0) {
            GGML_LOG_WARN("Alex_C_T optime: CUDA%d op mode held %llu computes until enqueued, %llu timed out (their op times are left out)\n",
                    device, (unsigned long long) d.n_hold, (unsigned long long) d.n_hold_out);
        }
        d.t_comp = d.t_ar = d.t_gap_ar = d.t_gap_c2ar = d.t_gap_cc = 0;
        d.n_ar = d.n_gap_cc = d.n_hold = d.n_hold_out = 0;
    }
    for (const auto & [nodes, g] : d.groups) {
        const double n = (double) g.n;
        char what[48];
        snprintf(what, sizeof what, "graphs of %d nodes", nodes);
        GGML_LOG_WARN("Alex_C_T optime: CUDA%d (%d SMs) %s: %llu computes, %llu as CUDA graph | ms per compute: "
                "step %.3f, GPU %.3f (%.0f %%), host enqueue %.3f, GPU idle %.3f\n", device, info.nsm, what,
                (unsigned long long) g.n, (unsigned long long) g.graphs, g.wall/n/1e3, g.gpu/n/1e3,
                g.wall > 0 ? 100.0*g.gpu/g.wall : 0.0, g.enq/n/1e3, std::max(0.0, g.wall - g.gpu)/n/1e3);
    }
    if (!d.keys.empty()) {
        std::vector<int> order(d.keys.size());
        double total = 0;
        for (size_t i = 0; i < order.size(); i++) {
            order[i] = (int) i;
            total += d.key_us[i];
        }
        std::sort(order.begin(), order.end(), [&](int x, int y) { return d.key_us[x] > d.key_us[y]; });
        const int top = std::min((int) order.size(), Alex_C_T_optime_env(getenv("GGML_CUDA_ALEX_C_T_OPTIME_TOP"), 20));
        const double n = (double) std::max<uint64_t>(1, d.n_window);
        GGML_LOG_WARN("Alex_C_T optime: CUDA%d ops, us per compute over %llu computes, %.1f us in all:\n", device,
                (unsigned long long) d.n_window, total/n);
        for (int r = 0; r < top; r++) {
            const int k = order[r];
            GGML_LOG_WARN("Alex_C_T optime: CUDA%d %8.1f us %5.1f %% %6.2f x  %s\n", device, d.key_us[k]/n,
                    total > 0 ? 100.0*d.key_us[k]/total : 0.0, (double) d.key_n[k]/n, d.keys[k].c_str());
        }
    }
    d.groups.clear();
    d.key_id.clear();
    d.keys.clear();
    d.key_us.clear();
    d.key_n.clear();
    d.n_window = 0;
}

// reads every finished compute at the front of the queue
static void Alex_C_T_optime_drain(int device, Alex_C_T_optime_dev & d) {
    while (!d.pend.empty()) {
        Alex_C_T_optime_compute & c = d.pend.front();
        if (c.wall_us < 0 || cudaEventQuery(c.b) != cudaSuccess) {
            (void) cudaGetLastError(); // cudaErrorNotReady is not an error here
            break;
        }
        const double t_c = 1e3*Alex_C_T_optime_ms(c.a, c.b);
        if (d.last_b != nullptr) {
            const double gap = std::max(0.0, 1e3*(double) Alex_C_T_optime_ms(d.last_b, c.a));
            if (d.last_ar) {
                d.t_gap_ar += gap;
            } else if (c.ar) {
                d.t_gap_c2ar += gap;
            } else {
                d.t_gap_cc += gap;
                d.n_gap_cc++;
            }
            d.pool.push_back(d.last_b);
        }
        d.last_b  = c.b;
        d.last_ar = c.ar;
        if (c.ar) {
            d.t_ar += t_c;
            d.n_ar++;
            d.pool.push_back(c.a);
            d.pend.pop_front();
            continue;
        }
        d.t_comp += t_c;
        Alex_C_T_optime_group & g = d.groups[c.n_nodes];
        g.n++;
        g.graphs += c.graph ? 1 : 0;
        g.wall   += c.wall_us;
        g.enq    += c.enq_us;
        g.gpu    += t_c;
        bool keep_ops = true;
        if (c.hold != 0) {
            d.n_hold++;
            if (__atomic_load_n(&d.hold_host[1 + c.hold % 1024], __ATOMIC_ACQUIRE) != 0) {
                d.n_hold_out++;
                keep_ops = false;
            }
        }
        for (size_t i = 0; i < c.ops.size(); i++) {
            cudaEvent_t next = i + 1 < c.ops.size() ? c.ops[i + 1].first : c.b;
            const int   k    = c.ops[i].second;
            if (keep_ops) {
                d.key_us[k] += 1e3*Alex_C_T_optime_ms(c.ops[i].first, next);
                d.key_n[k]++;
            }
            d.pool.push_back(c.ops[i].first);
        }
        d.pool.push_back(c.a);
        d.pend.pop_front();
        if (++d.n_window >= (uint64_t) Alex_C_T_optime_env(getenv("GGML_CUDA_ALEX_C_T_OPTIME_EVERY"), 200)) {
            Alex_C_T_optime_log(device, d);
        }
    }
}

// op mode: holds the stream until the host has enqueued the compute (flag[0] reaches seq), or until the timeout
static __global__ void Alex_C_T_optime_hold_k(const volatile unsigned int * flag, const unsigned int seq, const unsigned long long timeout_ns) {
    unsigned long long t0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    unsigned int out = 0;
    while ((int) (flag[0] - seq) < 0) {
        unsigned long long t;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
        if (t - t0 > timeout_ns) {
            out = 1;
            break;
        }
    }
    ((volatile unsigned int *) flag)[1 + seq % 1024] = out;
    __threadfence_system();
}

static bool Alex_C_T_optime_hold_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_ALEX_C_T_OPTIME_HOLD");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// at the start of ggml_backend_cuda_graph_compute, before a capture starts
static void Alex_C_T_optime_begin(ggml_backend_cuda_context * ctx, int n_nodes) {
    if (Alex_C_T_optime_mode() == 0) {
        return;
    }
    PASCAL_FIRED("0218");
    PASCAL_FIRED_MODE("diag-tracing", "auto");
    Alex_C_T_optime_dev & d = Alex_C_T_optime_get(ctx->device);
    std::lock_guard<std::mutex> lock(d.m);
    const int64_t now = Alex_C_T_optime_now();
    for (auto it = d.pend.rbegin(); it != d.pend.rend(); ++it) {   // the last compute (all-reduces after it are skipped)
        if (!it->ar) {
            if (it->wall_us < 0) {
                it->wall_us = (double) (now - it->t0_us);
            }
            break;
        }
    }
    Alex_C_T_optime_drain(ctx->device, d);
    if (d.t_window == 0) {
        d.t_window = now;
    }
    d.cur         = Alex_C_T_optime_compute();
    d.cur.t0_us   = now;
    d.cur.n_nodes = n_nodes;
    d.cur.a       = Alex_C_T_optime_event(d);
    d.in_compute  = true;
    cudaStream_t stream = ctx->stream(ctx->device, 0);
    if (Alex_C_T_optime_mode() == 2 && Alex_C_T_optime_hold_on()) {
        if (d.hold_host == nullptr) {
            void * p = nullptr;
            CUDA_CHECK(cudaHostAlloc(&p, 1025*sizeof(unsigned int), cudaHostAllocMapped | cudaHostAllocPortable));
            memset(p, 0, 1025*sizeof(unsigned int));
            void * dp = nullptr;
            CUDA_CHECK(cudaHostGetDevicePointer(&dp, p, 0));
            d.hold_host = (unsigned int *) p;
            d.hold_dev  = (unsigned int *) dp;
        }
        if (++d.hold_seq == 0) {
            d.hold_seq = 1;
        }
        d.cur.hold = d.hold_seq;
        const unsigned long long timeout_ns = 1000000ull*(unsigned long long) Alex_C_T_optime_env(getenv("GGML_CUDA_ALEX_C_T_OPTIME_HOLD_MS"), 100);
        Alex_C_T_optime_hold_k<<<1, 1, 0, stream>>>(d.hold_dev, d.cur.hold, timeout_ns);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaEventRecord(d.cur.a, stream));
}

// op mode: before node i is dispatched (nodes fused into an earlier one never get here, their time is in that node's)
static void Alex_C_T_optime_node(ggml_backend_cuda_context * ctx, const ggml_tensor * node) {
    if (Alex_C_T_optime_mode() != 2) {
        return;
    }
    Alex_C_T_optime_dev & d = Alex_C_T_optime_get(ctx->device);
    std::lock_guard<std::mutex> lock(d.m);
    if (!d.in_compute) {
        return;
    }
    const ggml_tensor * s0 = node->src[0];
    const ggml_tensor * s1 = node->src[1];
    char key[192];
    snprintf(key, sizeof key, "%s %s [%lld,%lld,%lld] x [%lld,%lld,%lld]", ggml_op_desc(node), ggml_type_name(s0 ? s0->type : node->type),
            (long long) (s0 ? s0->ne[0] : 0), (long long) (s0 ? s0->ne[1] : 0), (long long) (s0 ? s0->ne[2] : 0),
            (long long) (s1 ? s1->ne[0] : 0), (long long) (s1 ? s1->ne[1] : 0), (long long) (s1 ? s1->ne[2] : 0));
    auto it = d.key_id.find(key);
    int  k  = 0;
    if (it == d.key_id.end()) {
        k = (int) d.keys.size();
        d.key_id.emplace(key, k);
        d.keys.emplace_back(key);
        d.key_us.push_back(0.0);
        d.key_n.push_back(0);
    } else {
        k = it->second;
    }
    cudaEvent_t e = Alex_C_T_optime_event(d);
    CUDA_CHECK(cudaEventRecord(e, ctx->stream(ctx->device, 0)));
    d.cur.ops.emplace_back(e, k);
}

// at the end of ggml_backend_cuda_graph_compute, after the graph launches
static void Alex_C_T_optime_end(ggml_backend_cuda_context * ctx, bool used_cuda_graph) {
    if (Alex_C_T_optime_mode() == 0) {
        return;
    }
    Alex_C_T_optime_dev & d = Alex_C_T_optime_get(ctx->device);
    std::lock_guard<std::mutex> lock(d.m);
    if (!d.in_compute) {
        return;
    }
    d.cur.b      = Alex_C_T_optime_event(d);
    d.cur.graph  = used_cuda_graph;
    CUDA_CHECK(cudaEventRecord(d.cur.b, ctx->stream(ctx->device, 0)));
    d.cur.enq_us = (double) (Alex_C_T_optime_now() - d.cur.t0_us);
    if (d.cur.hold != 0) {
        __atomic_store_n(&d.hold_host[0], d.cur.hold, __ATOMIC_RELEASE);   // the whole compute is enqueued: let it run
    }
    d.pend.push_back(std::move(d.cur));
    d.cur        = Alex_C_T_optime_compute();
    d.in_compute = false;
}

// around an all-reduce (or broadcast) between two computes, on the device's main stream; nothing while a stream captures
static void Alex_C_T_optime_ar(ggml_backend_cuda_context * ctx, bool begin) {
    if (Alex_C_T_optime_mode() == 0) {
        return;
    }
    Alex_C_T_optime_dev & d = Alex_C_T_optime_get(ctx->device);
    std::lock_guard<std::mutex> lock(d.m);
    if (d.in_compute) {
        return;   // an all-reduce from inside a compute is part of that compute
    }
    cudaStream_t stream = ctx->stream(ctx->device, 0);
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        if (!begin && !d.pend.empty() && d.pend.back().ar && d.pend.back().wall_us < 0) {
            d.pool.push_back(d.pend.back().a);
            d.pend.pop_back();
        }
        return;
    }
    ggml_cuda_set_device(ctx->device);
    if (begin) {
        Alex_C_T_optime_compute c;
        c.ar      = true;
        c.n_nodes = 0;
        c.a       = Alex_C_T_optime_event(d);
        CUDA_CHECK(cudaEventRecord(c.a, stream));
        d.pend.push_back(std::move(c));   // wall_us < 0 until the end is recorded
        return;
    }
    if (d.pend.empty() || !d.pend.back().ar || d.pend.back().wall_us >= 0) {
        return;
    }
    Alex_C_T_optime_compute & c = d.pend.back();
    c.b       = Alex_C_T_optime_event(d);
    CUDA_CHECK(cudaEventRecord(c.b, stream));
    c.wall_us = 0;
}
