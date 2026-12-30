#include "ggml-pascal-host-modes.h"
// 0169: deferred upload of small mirrored graph inputs.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
// local patch 0169: deferred upload of small MIRRORED graph inputs. llama sets every graph input with a synchronous
// ggml_backend_tensor_set; on the meta backend that is one pageable cudaMemcpyAsync + cudaStreamSynchronize per input
// and GPU (~15 inputs x 2 GPUs per graph, ~300 us of host time at every graph boundary while both GPUs idle; nsys 12-06).
// Writes into COMPUTE buffers are staged on the host instead and uploaded at the next meta graph_compute: one host memcpy
// into a pinned buffer, then async copies on each GPU's own compute stream (stream order covers the graph, no host sync).
// Every other access to meta buffers (get/memset/clear/reset/non-deferred set) flushes synchronously first, so the
// observable result is unchanged. Events: the pinned staging is reused only after the previous copies completed, and a
// graph of another meta backend (another context / lane) waits for the last flush before it runs. GGML_META_LP169=0 disables.
namespace lp169 {
typedef bool (*scatter_fn_t)(ggml_backend_t, const void *, int);
struct entry {
    ggml_backend_buffer_t mbuf;
    ggml_backend_buffer_t sbuf;
    void *                dst;
    size_t                size;
    size_t                soff;
};
static constexpr int SLOTS = 128; // uploads that can be under way
struct dev_state {
    ggml_backend_dev_t   dev         = nullptr;
    ggml_backend_event_t ev          = nullptr;
    ggml_backend_t       rec_backend = nullptr;
    bool                 valid       = false;
    bool                 looked      = false; // 0169b
    scatter_fn_t         scatter     = nullptr;
    ggml_backend_buffer_t stage      = nullptr; // 0169c: device copy of the packed blob (one DMA, then the scatter reads VRAM)
    ggml_backend_event_t ring_ev[SLOTS]    = {};  // 0169f: per upload, recorded after it
    bool                 ring_valid[SLOTS] = {};
    int                  last_k        = -1;
};
static std::mutex             mtx;
static std::atomic<bool>      any{false};
static std::vector<entry>     pending;
static std::vector<uint8_t>   host;
static std::vector<dev_state> devs;
// 0169f: ring of pinned staging slots (and matching regions of each GPU's VRAM staging buffer). A flush waits only
// for the uploads of the slot it reuses, RING flushes ago; 0169e waited for the previous flush, which blocked the host
// behind queued graphs (test box 2 q38 32k +3.5 %).
// Alex_C_T: an upload takes only the bytes that it needs, and a flush waits for the uploads in the bytes it reuses. With 8 fixed
// slots the draft, which reads a prompt ubatch in 32 small graphs, made the host wait for the target.
static constexpr int          RING = 8;             // the ring holds RING uploads of the largest size
static ggml_backend_buffer_t  ring_pin = nullptr;
static size_t                 ring_cap = 0;         // largest upload
static size_t                 ring_head = 0;
static int                    ring_i   = 0;
static size_t                 slot_off[SLOTS] = {};
static size_t                 slot_len[SLOTS] = {}; // 0 = free

static void ring_wait(int k) {
    for (dev_state & d : devs) {
        if (d.ring_valid[k]) {
            ggml_backend_event_synchronize(d.ring_ev[k]);
            d.ring_valid[k] = false;
        }
    }
    slot_len[k] = 0;
}

// the bytes [off, off + len) of the ring for upload slot k
static size_t ring_take(int k, size_t len) {
    if (ring_head + len > RING*ring_cap) {
        ring_head = 0;
    }
    const size_t off = ring_head;
    for (int i = 0; i < SLOTS; i++) {
        if (i == k || (slot_len[i] > 0 && off < slot_off[i] + slot_len[i] && slot_off[i] < off + len)) {
            ring_wait(i);
        }
    }
    ring_head   = off + len;
    slot_off[k] = off;
    slot_len[k] = len;
    return off;
}

// 0 = off, 1 = async copy per input, 2 (default) = one scatter kernel per GPU (0169b, CUDA only; falls back to 1)
static int mode() {
    static const int m = [] { const char * v = getenv("GGML_META_LP169"); const int n = v == nullptr ? 2 : atoi(v); return PASCAL_ON("0169", n != 0) ? (n != 0 ? n : 2) : 0; }();
    return ggml_pascal_meta_transfer_on() ? m : 0;
}
static bool enabled() {
    return mode() != 0;
}
struct seg {
    unsigned long long src;
    unsigned long long dst;
    unsigned int       size;
    unsigned int       pad;
};
// 0169e: stage only small inputs (decode inputs are <= ~100 KB). Large ones (the KQ mask at long context, prefill ubatches)
// keep the direct path: staging them costs two host copies (gate 12-06: q36 32k decode +5 %, prefill -1.2 % with 16 MiB).
static size_t max_bytes() {
    static const size_t m = [] { const char * v = getenv("GGML_META_LP169_MAX"); return v ? (size_t) atoll(v) : (size_t) (256u << 10); }();
    return m;
}

static void fake_tensor(ggml_tensor & t, const entry & e) {
    memset(&t, 0, sizeof(t));
    t.type   = GGML_TYPE_I8;
    t.ne[0]  = (int64_t) e.size;
    t.ne[1]  = t.ne[2] = t.ne[3] = 1;
    t.nb[0]  = 1;
    t.nb[1]  = t.nb[2] = t.nb[3] = e.size;
    t.buffer = e.sbuf;
    t.data   = e.dst;
}

// 0169 (Alex_C_T): the devices whose earlier graph may still read the old values of staged inputs. The upload is safe without
// a wait as long as it goes through the streams of that graph, see flush_async()
static std::vector<ggml_backend_t> in_flight;

static void wait_in_flight(ggml_backend_t const * except, size_t n) {
    for (ggml_backend_t b : in_flight) {
        if (std::find(except, except + n, b) == except + n) {
            ggml_backend_synchronize(b);
        }
    }
    in_flight.clear();
}

static void flush_sync_locked() {
    wait_in_flight(nullptr, 0);
    for (const entry & e : pending) {
        ggml_tensor t;
        fake_tensor(t, e);
        ggml_backend_tensor_set(&t, host.data() + e.soff, 0, e.size);
    }
    pending.clear();
    host.clear();
    any.store(false, std::memory_order_release);
}

static void flush_sync() {
    if (!any.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtx);
    flush_sync_locked();
}

// 0169e: a direct (non-staged) write flushes the staged writes only when its device ranges overlap one of them
static void flush_sync_if_overlap(const ggml_tensor * tensor, size_t n_bufs) {
    if (!any.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtx);
    bool hit = false;
    for (size_t j = 0; j < n_bufs && !hit; j++) {
        const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        if (st == nullptr || st->data == nullptr) {
            hit = true;
            break;
        }
        const char * a0 = (const char *) st->data;
        const char * a1 = a0 + ggml_nbytes(st);
        for (const entry & e : pending) {
            const char * b0 = (const char *) e.dst;
            const char * b1 = b0 + e.size;
            if (a0 < b1 && b0 < a1) {
                hit = true;
                break;
            }
        }
    }
    if (hit) {
        flush_sync_locked();
    }
}

static void drop(ggml_backend_buffer_t mbuf) {
    if (!any.load(std::memory_order_acquire)) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtx);
    pending.erase(std::remove_if(pending.begin(), pending.end(), [mbuf](const entry & e) { return e.mbuf == mbuf; }), pending.end());
    if (pending.empty()) {
        host.clear();
        any.store(false, std::memory_order_release);
    }
}

// 0169: whether defer() will take a write of the whole tensor
static bool would_defer(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t n_bufs, size_t size) {
    if (!enabled() || size == 0 || size > max_bytes() || n_bufs > 16 || ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    for (size_t j = 0; j < n_bufs; j++) {
        const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        if ((st->view_src ? st->view_src->buffer : st->buffer) == nullptr || st->data == nullptr || size > ggml_nbytes(st)) {
            return false;
        }
    }
    return true;
}

static void add_in_flight(ggml_backend_t b) {
    std::lock_guard<std::mutex> lk(mtx);
    if (std::find(in_flight.begin(), in_flight.end(), b) == in_flight.end()) {
        in_flight.push_back(b);
    }
}

static bool defer(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, size_t n_bufs, const void * data, size_t offset, size_t size) {
    if (!enabled() || size == 0 || size > max_bytes() || ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    entry es[16];
    if (n_bufs > 16) {
        return false;
    }
    for (size_t j = 0; j < n_bufs; j++) {
        const ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, j);
        ggml_backend_buffer_t sb = st->view_src ? st->view_src->buffer : st->buffer;
        if (sb == nullptr || st->data == nullptr || offset + size > ggml_nbytes(st)) {
            return false;
        }
        es[j] = { buffer, sb, (char *) st->data + offset, size, 0 };
    }
    std::lock_guard<std::mutex> lk(mtx);
    const size_t soff = (host.size() + 63) & ~size_t(63);
    host.resize(soff + size);
    memcpy(host.data() + soff, data, size);
    for (size_t j = 0; j < n_bufs; j++) {
        es[j].soff = soff;
        pending.push_back(es[j]);
    }
    any.store(true, std::memory_order_release);
    PASCAL_FIRED("0169");
    PASCAL_FIRED_MODE("meta-transfer", "auto");
    return true;
}

static dev_state & state_for(ggml_backend_dev_t dev) {
    for (dev_state & d : devs) {
        if (d.dev == dev) {
            return d;
        }
    }
    devs.push_back({});
    devs.back().dev = dev;
    return devs.back();
}

static void flush_async(ggml_backend_t const * backends, size_t n) {
    std::lock_guard<std::mutex> lk(mtx);
    wait_in_flight(backends, n); // 0169: the streams of these backends keep the order, others do not
    if (pending.empty()) {
        // a graph of another meta backend may read inputs uploaded on the last flusher's streams
        for (size_t j = 0; j < n; j++) {
            for (dev_state & d : devs) {
                if (d.valid && d.last_k >= 0 && d.rec_backend != backends[j] && d.dev == ggml_backend_get_device(backends[j])) {
                    ggml_backend_event_wait(backends[j], d.ring_ev[d.last_k]);
                }
            }
        }
        return;
    }
    const size_t data_bytes = (host.size() + 63) & ~size_t(63);
    const size_t need = data_bytes + pending.size()*sizeof(seg) + 64*16;
    if (need > ring_cap) {
        // grow every slot: wait for all outstanding uploads first (rare: the first flushes only)
        for (int k = 0; k < SLOTS; k++) {
            ring_wait(k);
        }
        for (dev_state & d : devs) {
            if (d.stage != nullptr) {
                ggml_backend_buffer_free(d.stage);
                d.stage = nullptr;
            }
        }
        if (ring_pin != nullptr) {
            ggml_backend_buffer_free(ring_pin);
            ring_pin = nullptr;
        }
        ring_cap  = (std::max<size_t>(2*need, 1u << 20) + 4095) & ~size_t(4095);
        ring_head = 0;
    }
    const int slot = ring_i;
    ring_i = (ring_i + 1) % SLOTS;
    const size_t slot_size = (need + 4095) & ~size_t(4095);
    const size_t base      = ring_take(slot, slot_size);
    if (ring_pin == nullptr) {
        ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends[0]));
        if (hbt != nullptr) {
            ring_pin = ggml_backend_buft_alloc_buffer(hbt, RING*ring_cap);
        }
    }
    char * pinned = ring_pin != nullptr ? (char *) ggml_backend_buffer_get_base(ring_pin) + base : nullptr;
    const uint8_t * src = host.data();
    if (pinned != nullptr) {
        memcpy(pinned, host.data(), host.size());
        src = (const uint8_t *) pinned;
    }
    bool used[16] = {};
    bool done[16] = {};
    if (mode() == 2 && pinned != nullptr) {
        // 0169b/c: per GPU a segment table after the data; one DMA of data + table into this slot's region of the
        // GPU's VRAM staging buffer, then one scatter kernel on that GPU's compute stream
        size_t tab_off = data_bytes;
        for (size_t j = 0; j < n && j < 16; j++) {
            dev_state & d = state_for(ggml_backend_get_device(backends[j]));
            if (!d.looked) {
                d.looked = true;
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d.dev);
                d.scatter = reg ? (scatter_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_lp169_scatter") : nullptr;
            }
            if (d.scatter == nullptr) {
                continue;
            }
            ggml_backend_buffer_type_t bt = ggml_backend_get_default_buffer_type(backends[j]);
            int cnt = 0;
            for (const entry & e : pending) {
                cnt += ggml_backend_buffer_get_type(e.sbuf) == bt;
            }
            if (cnt == 0) {
                continue;
            }
            const size_t tab_bytes = ((cnt*sizeof(seg)) + 63) & ~size_t(63);
            const size_t blob      = tab_off + tab_bytes; // data + earlier GPUs' tables (unused here) + this table
            if (blob > slot_size) {
                continue;
            }
            if (d.stage == nullptr) {
                d.stage = ggml_backend_buft_alloc_buffer(bt, RING*ring_cap);
            }
            if (d.stage == nullptr) {
                continue;
            }
            char * dbase = (char *) ggml_backend_buffer_get_base(d.stage) + base;
            seg * tab = (seg *) (pinned + tab_off);
            int k = 0;
            for (const entry & e : pending) {
                if (ggml_backend_buffer_get_type(e.sbuf) == bt) {
                    tab[k++] = { (unsigned long long) (uintptr_t) (dbase + e.soff), (unsigned long long) (uintptr_t) e.dst, (unsigned int) e.size, 0u };
                }
            }
            // one H2D DMA: the data and this GPU's table (the region in between holds other GPUs' tables, harmless)
            ggml_tensor st;
            entry se = { nullptr, d.stage, dbase, blob, 0 };
            fake_tensor(st, se);
            ggml_backend_tensor_set_async(backends[j], &st, pinned, 0, blob);
            if (d.scatter(backends[j], dbase + tab_off, cnt)) {
                used[j] = true;
                done[j] = true;
                tab_off += tab_bytes;
            }
        }
    }
    for (const entry & e : pending) {
        ggml_tensor t;
        fake_tensor(t, e);
        size_t j = n;
        for (size_t k = 0; k < n && k < 16; k++) {
            if (ggml_backend_get_default_buffer_type(backends[k]) == ggml_backend_buffer_get_type(e.sbuf)) {
                j = k;
                break;
            }
        }
        if (j == n || j >= 16) {
            ggml_backend_tensor_set(&t, host.data() + e.soff, 0, e.size);
            continue;
        }
        if (done[j]) {
            continue; // 0169b: uploaded by the scatter kernel
        }
        ggml_backend_tensor_set_async(backends[j], &t, src + e.soff, 0, e.size);
        used[j] = true;
    }
    for (size_t j = 0; j < n && j < 16; j++) {
        if (!used[j]) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backends[j]);
        dev_state & d = state_for(dev);
        if (d.ring_ev[slot] == nullptr) {
            d.ring_ev[slot] = ggml_backend_event_new(dev);
        }
        if (d.ring_ev[slot] != nullptr) {
            ggml_backend_event_record(d.ring_ev[slot], backends[j]);
            d.ring_valid[slot] = true;
            d.last_k           = slot;
            d.rec_backend      = backends[j];
            d.valid            = true;
        } else {
            ggml_backend_synchronize(backends[j]);
        }
    }
    pending.clear();
    host.clear();
    any.store(false, std::memory_order_release);
}
} // namespace lp169

