// Alex_C.T: a simulated GPU for tests without one. Its memory is memory of this process that is not host memory for ggml, it is
// counted and can run out, every backend (stream) takes some of it, uploads run as late as allowed, and graphs run on the CPU.
#pragma once

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "../../../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <iterator>
#include <map>
#include <mutex>
#include <string>

struct sim_gpu {
    std::string         name;
    size_t              total  = 0;
    size_t              stream = 4u << 20;   // what one backend takes
    std::atomic<size_t> used{0};
    std::atomic<int>    allocs{0};

    ggml_backend_buffer_type buft;
    ggml_backend_device      dev;

    bool take(size_t n) {
        if (used.fetch_add(n) + n > total) {
            used -= n;
            return false;
        }
        return true;
    }
    sim_gpu(const std::string & name, size_t total, ggml_backend_reg_t reg = nullptr);
};

struct sim_buffer {
    sim_gpu * gpu;
    void *    mem;
};

// pinned host memory: an upload from it may read it late, one from any other memory has read it when the call returns
struct sim_pinned {
    std::mutex                        mtx;
    std::map<const uint8_t *, size_t> ranges;

    static sim_pinned & get() {
        static sim_pinned p;
        return p;
    }
    bool has(const void * ptr) {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = ranges.upper_bound((const uint8_t *) ptr);
        return it != ranges.begin() && (const uint8_t *) ptr < std::prev(it)->first + std::prev(it)->second;
    }
};

struct sim_stream {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    std::deque<std::function<void()>> todo;
    size_t queued = 0;
    size_t done   = 0;

    ~sim_stream() { ggml_backend_free(cpu); }
    void upload(const void * src, std::function<void()> f) {
        todo.push_back(std::move(f));
        queued++;
        if (!sim_pinned::get().has(src)) {
            run(queued);
        }
    }
    void run(size_t until) {
        while (done < until) {
            todo.front()();
            todo.pop_front();
            done++;
        }
    }
};

struct sim_event {
    sim_stream * stream = nullptr;
    size_t       pos    = 0;
};

static inline sim_gpu *    sim_of(ggml_backend_dev_t dev)      { return (sim_gpu *) dev->context; }
static inline sim_stream * sim_stream_of(ggml_backend_t b)     { return (sim_stream *) b->context; }
static inline uint8_t *    sim_at(ggml_tensor * t, size_t off) { return (uint8_t *) t->data + off; }

static inline ggml_backend_buffer_type_t sim_host_buft(ggml_backend_dev_t dev) {
    static ggml_backend_buffer_type buft = [dev] {
        ggml_backend_buffer_type b = *ggml_backend_cpu_buffer_type();
        b.device             = dev;
        b.iface.get_name     = [](ggml_backend_buffer_type_t) { return "SIM_Host"; };
        b.iface.alloc_buffer = [](ggml_backend_buffer_type_t self, size_t size) {
            ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
            static const auto cpu_free = buf->iface.free_buffer;
            auto & p = sim_pinned::get();
            std::lock_guard<std::mutex> lock(p.mtx);
            p.ranges[(const uint8_t *) ggml_backend_buffer_get_base(buf)] = size;
            buf->buft              = self;
            buf->iface.free_buffer = [](ggml_backend_buffer_t x) {
                auto & q = sim_pinned::get();
                {
                    std::lock_guard<std::mutex> lk(q.mtx);
                    q.ranges.erase((const uint8_t *) ggml_backend_buffer_get_base(x));
                }
                cpu_free(x);
            };
            return buf;
        };
        return b;
    }();
    return &buft;
}

static inline ggml_backend_buffer_i sim_buffer_iface() {
    ggml_backend_buffer_i i = {};
    i.free_buffer = [](ggml_backend_buffer_t b) {
        auto * s = (sim_buffer *) b->context;
        s->gpu->used -= b->size;
        free(s->mem);
        delete s;
    };
    i.get_base      = [](ggml_backend_buffer_t b) { return ((sim_buffer *) b->context)->mem; };
    i.memset_tensor = [](ggml_backend_buffer_t, ggml_tensor * t, uint8_t v, size_t off, size_t n) { memset(sim_at(t, off), v, n); };
    i.set_tensor    = [](ggml_backend_buffer_t, ggml_tensor * t, const void * d, size_t off, size_t n) { memcpy(sim_at(t, off), d, n); };
    i.get_tensor    = [](ggml_backend_buffer_t, const ggml_tensor * t, void * d, size_t off, size_t n) { memcpy(d, (const uint8_t *) t->data + off, n); };
    i.clear         = [](ggml_backend_buffer_t b, uint8_t v) { memset(((sim_buffer *) b->context)->mem, v, b->size); };
    return i;
}

static inline ggml_backend_buffer_type_i sim_buft_iface() {
    ggml_backend_buffer_type_i i = {};
    i.get_name     = [](ggml_backend_buffer_type_t b) { return sim_of(b->device)->name.c_str(); };
    i.alloc_buffer = [](ggml_backend_buffer_type_t b, size_t size) -> ggml_backend_buffer_t {
        sim_gpu * g = sim_of(b->device);
        if (!g->take(size)) {
            return nullptr;
        }
        g->allocs++;
        return ggml_backend_buffer_init(b, sim_buffer_iface(), new sim_buffer { g, aligned_alloc(64, GGML_PAD(size + 64, 64)) }, size);
    };
    i.get_alignment = [](ggml_backend_buffer_type_t) { return (size_t) 64; };
    return i;
}

static inline ggml_backend_i sim_backend_iface() {
    ggml_backend_i i = {};
    i.get_name = [](ggml_backend_t b) { return sim_of(b->device)->name.c_str(); };
    i.free     = [](ggml_backend_t b) {
        sim_of(b->device)->used -= sim_of(b->device)->stream;
        delete sim_stream_of(b);
        delete b;
    };
    i.set_tensor_async = [](ggml_backend_t b, ggml_tensor * t, const void * d, size_t off, size_t n) {
        uint8_t * dst = sim_at(t, off);   // the tensor may be gone when the copy runs
        sim_stream_of(b)->upload(d, [=] { memcpy(dst, d, n); });
    };
    i.set_tensor_2d_async = [](ggml_backend_t b, ggml_tensor * t, const void * d, size_t off, size_t size, size_t n, size_t st, size_t sd) {
        uint8_t * dst = sim_at(t, off);
        sim_stream_of(b)->upload(d, [=] {
            for (size_t k = 0; k < n; ++k) {
                memcpy(dst + k*st, (const uint8_t *) d + k*sd, size);
            }
        });
    };
    i.get_tensor_async = [](ggml_backend_t b, const ggml_tensor * t, void * d, size_t off, size_t n) {
        sim_stream_of(b)->run(sim_stream_of(b)->queued);
        memcpy(d, (const uint8_t *) t->data + off, n);
    };
    i.synchronize   = [](ggml_backend_t b) { sim_stream_of(b)->run(sim_stream_of(b)->queued); };
    i.graph_compute = [](ggml_backend_t b, ggml_cgraph * g) {
        sim_stream_of(b)->run(sim_stream_of(b)->queued);
        return ggml_backend_graph_compute(sim_stream_of(b)->cpu, g);
    };
    i.event_record  = [](ggml_backend_t b, ggml_backend_event_t e) { *(sim_event *) e->context = { sim_stream_of(b), sim_stream_of(b)->queued }; };
    i.event_wait    = [](ggml_backend_t, ggml_backend_event_t e) {
        auto * ev = (sim_event *) e->context;
        if (ev->stream) {
            ev->stream->run(ev->pos);
        }
    };
    return i;
}

static inline ggml_backend_device_i sim_dev_iface() {
    ggml_backend_device_i i = {};
    i.get_name        = [](ggml_backend_dev_t d) { return sim_of(d)->name.c_str(); };
    i.get_description = [](ggml_backend_dev_t) { return "simulated GPU"; };
    i.get_memory      = [](ggml_backend_dev_t d, size_t * f, size_t * t) {
        *t = sim_of(d)->total;
        *f = *t - std::min<size_t>(*t, sim_of(d)->used);
    };
    i.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    i.get_props       = [](ggml_backend_dev_t d, ggml_backend_dev_props * p) {
        *p = {};
        p->name        = sim_of(d)->name.c_str();
        p->description = "simulated GPU";
        p->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
        p->caps.async = p->caps.events = p->caps.host_buffer = p->caps.mmap_support = true;
        ggml_backend_dev_memory(d, &p->memory_free, &p->memory_total);
    };
    i.init_backend    = [](ggml_backend_dev_t d, const char *) -> ggml_backend_t {
        static ggml_guid guid = { 0x41, 0x4c, 0x53 };
        return sim_of(d)->take(sim_of(d)->stream) ? new ggml_backend { &guid, sim_backend_iface(), d, new sim_stream } : nullptr;
    };
    i.get_buffer_type = [](ggml_backend_dev_t d) { return &sim_of(d)->buft; };
    i.get_host_buffer_type = sim_host_buft;
    i.supports_op     = [](ggml_backend_dev_t, const ggml_tensor * op) {
        return ggml_backend_dev_supports_op(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU), op);
    };
    i.supports_buft   = [](ggml_backend_dev_t d, ggml_backend_buffer_type_t b) { return b->device == d; };
    i.event_new       = [](ggml_backend_dev_t d) { return new ggml_backend_event { d, new sim_event }; };
    i.event_free      = [](ggml_backend_dev_t, ggml_backend_event_t e) { delete (sim_event *) e->context; delete e; };
    i.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t e) {
        auto * ev = (sim_event *) e->context;
        if (ev->stream) {
            ev->stream->run(ev->pos);
        }
    };
    return i;
}

static inline ggml_backend_reg_t sim_reg() {   // a registry of its own; the devices are registered one by one
    static ggml_backend_reg reg = [] {
        ggml_backend_reg r = {};
        r.api_version            = GGML_BACKEND_API_VERSION;
        r.iface.get_name         = [](ggml_backend_reg_t) { return "SIM"; };
        r.iface.get_device_count = [](ggml_backend_reg_t) { return (size_t) 0; };
        return r;
    }();
    return &reg;
}

inline sim_gpu::sim_gpu(const std::string & name, size_t total, ggml_backend_reg_t reg) : name(name), total(total) {
    dev  = { sim_dev_iface(), reg ? reg : sim_reg(), this };
    buft = { sim_buft_iface(), &dev, nullptr };
}
