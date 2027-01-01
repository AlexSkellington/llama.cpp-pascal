#include "ggml-pascal-host-modes.h"
// 0170 / 0182: concurrent per-device graph launch.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
// local patch 0170: concurrent per-device graph launch. The meta backend launched each subgraph on GPU 0, then GPU 1,
// ... from one thread; at a graph boundary the GPUs are idle, so GPU j waited for the launches (first cudaGraphLaunch
// ~50-110 us) of GPUs 0..j-1 as well. With the pool, GPUs 1.. are launched by their own spinning worker thread while
// the main thread launches GPU 0; the main thread waits for all launches before the AllReduce of the subgraph.
// GGML_META_LP170: 0 = off, 1 = first subgraph of each graph only (the boundary), 2 = every subgraph (default, 0170d),
// 3 (0170b/c) = when every AllReduce of the graph is a 2-GPU direct-P2P one (lp0029: decode-sized), each device's thread
// enqueues its whole sequence (subgraphs + its half of each AllReduce); else as 2.
// 0170c: the two threads meet at a spin barrier after enqueuing their halves of AllReduce i, before subgraph i+1.
// Without it (0170b) a thread could start subgraph i+1 while the peer's half of AllReduce i was not yet enqueued;
// a lazy CUDA module load in subgraph i+1 waits for its GPU to drain, the GPU spins in its half of AllReduce i waiting
// for the peer, and the peer thread waits behind the module load's driver lock: deadlock (seen at warmup, test box 1 12-07).
// With the barrier the peer half is always already enqueued, so every spin ends (the ordering argument of mode 0/2).
// GGML_META_LP170_SPIN_US: how long an idle worker spins before it sleeps. 0170f: 3000 (was 20000, longer than a whole token, so two
// workers kept two CPU cores busy for the whole answer), and wake() at the start of a graph, before the plan lookup, hides the futex wake.
namespace lp170 {
static int mode() {
    static const int m = [] { const char * v = getenv("GGML_META_LP170"); const int n = v == nullptr ? 2 : atoi(v); return PASCAL_ON("0170", n != 0) ? (n != 0 ? n : 2) : 0; }();
    return ggml_pascal_meta_scheduling_on() ? m : 0;
}
// 0170e: only decode-sized graphs (launch-bound) use the launch threads: the first AllReduce tensor of the graph must
// have <= GGML_META_LP170_MAX_NE elements (default 65536: decode and draft verification of two slots). Prefill graphs
// are GPU-bound; there the spinning worker only took a CPU from the batch threads (test box 2 production pinning, Qwen3.6
// prefill -1.2 / -2.2 % at 4k / 16k).
static int64_t max_ne() {
    static const int64_t ne = [] { const char * v = getenv("GGML_META_LP170_MAX_NE"); return v == nullptr ? (int64_t) 65536 : (int64_t) atoll(v); }();
    return ne;
}
static int64_t spin_us() {
    static const int64_t us = [] { const char * v = getenv("GGML_META_LP170_SPIN_US"); return v == nullptr ? (int64_t) 3000 : (int64_t) atoll(v); }();
    return us;
}
static inline void cpu_relax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}
// local patch 0182: after GGML_META_LP170_PURE_US (default 50) of pure spinning, waiting threads also sched_yield, so a
// busy machine gets the core back while an idle one keeps the same wake latency. GGML_META_LP170_YIELD=0 disables.
static bool yield_on() {
    static const bool on = [] { const char * v = getenv("GGML_META_LP170_YIELD"); return PASCAL_ON("0182", v == nullptr || atoi(v) != 0); }();
    return on;
}
static int64_t pure_spin_us() {
    static const int64_t us = [] { const char * v = getenv("GGML_META_LP170_PURE_US"); return v == nullptr ? (int64_t) 50 : (int64_t) atoll(v); }();
    return us;
}
// call in a spin loop with the loop's start time and iteration count
static inline void spin_step(std::chrono::steady_clock::time_point t0, uint32_t it) {
    cpu_relax();
    if (yield_on() && (it & 63) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(pure_spin_us())) {
        PASCAL_FIRED("0182");
        std::this_thread::yield();
    }
}
} // namespace lp170

struct lp170_pool {
    struct worker {
        std::thread             th;
        std::atomic<uint64_t>   posted{0};
        std::atomic<uint64_t>   done{0};
        std::atomic<bool>       sleeping{false};
        std::atomic<uint64_t>   woken{0};     // 0170f: a graph starts, work follows soon
        std::mutex              m;
        std::condition_variable cv;
        // the job: written by the main thread before posted is bumped, read by the worker after it sees the bump
        ggml_backend_t                    backend = nullptr;
        ggml_cgraph *                     g       = nullptr;
        std::vector<ggml_backend_event_t> waits;
        ggml_backend_event_t              rec     = nullptr;
        std::function<ggml_status()>      fn;      // 0170b: if set, run instead of the single-graph job
        ggml_status                       st      = GGML_STATUS_SUCCESS;
    };
    std::vector<std::unique_ptr<worker>> w;
    std::atomic<bool>                    stop{false};

    explicit lp170_pool(size_t n) {
        for (size_t k = 0; k < n; k++) {
            w.emplace_back(new worker());
        }
        for (size_t k = 0; k < n; k++) {
            worker * wk = w[k].get();
            wk->th = std::thread([this, wk] { run(wk); });
        }
    }
    ~lp170_pool() {
        stop.store(true);
        for (auto & wk : w) {
            std::lock_guard<std::mutex> lk(wk->m);
            wk->cv.notify_one();
        }
        for (auto & wk : w) {
            if (wk->th.joinable()) {
                wk->th.join();
            }
        }
    }
    void run(worker * wk) {
        uint64_t seen = 0;
        for (;;) {
            auto     t0 = std::chrono::steady_clock::now();
            uint32_t it = 0;
            while (wk->posted.load(std::memory_order_acquire) == seen && !stop.load(std::memory_order_relaxed)) {
                lp170::spin_step(t0, it);
                if ((++it & 1023) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(lp170::spin_us())) {
                    std::unique_lock<std::mutex> lk(wk->m);
                    wk->sleeping.store(true);
                    const uint64_t w0 = wk->woken.load();
                    wk->cv.wait(lk, [&] { return wk->posted.load() != seen || wk->woken.load() != w0 || stop.load(); });
                    wk->sleeping.store(false);
                    t0 = std::chrono::steady_clock::now();
                }
            }
            if (stop.load()) {
                return;
            }
            seen = wk->posted.load(std::memory_order_acquire);
            if (wk->fn) {
                wk->st = wk->fn();
                wk->fn = nullptr;
                wk->done.store(seen, std::memory_order_release);
                continue;
            }
            for (ggml_backend_event_t ev : wk->waits) {
                ggml_backend_event_wait(wk->backend, ev);
            }
            wk->st = ggml_backend_graph_compute_async(wk->backend, wk->g);
            if (wk->st == GGML_STATUS_SUCCESS && wk->rec != nullptr) {
                ggml_backend_event_record(wk->rec, wk->backend);
            }
            wk->done.store(seen, std::memory_order_release);
        }
    }
    void wake() {   // 0170f
        for (auto & wk : w) {
            if (wk->sleeping.load()) {
                std::lock_guard<std::mutex> lk(wk->m);
                wk->woken.fetch_add(1);
                wk->cv.notify_one();
            }
        }
    }
    void post(size_t k) {
        worker * wk = w[k].get();
        wk->posted.store(wk->posted.load(std::memory_order_relaxed) + 1); // seq_cst: pairs with sleeping (no lost wake)
        if (wk->sleeping.load()) {
            std::lock_guard<std::mutex> lk(wk->m);
            wk->cv.notify_one();
        }
    }
    ggml_status wait(size_t k) {
        worker * wk = w[k].get();
        const uint64_t want = wk->posted.load(std::memory_order_relaxed);
        const auto t0 = std::chrono::steady_clock::now();
        uint32_t it = 0;
        while (wk->done.load(std::memory_order_acquire) != want) {
            lp170::spin_step(t0, it++);
        }
        return wk->st;
    }
};

