// Alex_C.T direct loader (Alex_C.T Pascal fork), opt-in: LLAMA_DIRECT_LOAD=1. docs/backend/pascal/load.md.

#include "ggml-pascal-host-modes.h"
#include "llama-direct-load.h"
#include "llama-direct-load-core.h"

#include "../../llama-impl.h"

#include "ggml-backend.h"
#include "ggml-pascal.h"
#include "../../../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <string>
#include <thread>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

bool llama_direct_load_enabled() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_DIRECT_LOAD");
        return v && atoi(v) != 0;
    }();
    return ggml_pascal_load_model_on() && PASCAL_ON("0215", on);
}

static size_t dl_env_size(const char * v, size_t def, size_t lo, size_t hi) {
    if (!v || !*v) {
        return def;
    }
    const long long x = atoll(v);
    return x < (long long) lo ? lo : x > (long long) hi ? hi : (size_t) x;
}

namespace {

struct dl_tensor {
    ggml_tensor *   t;
    llama_dl::layout L;
    ggml_tensor *   dst [llama_dl::MAX_DEV] = {};
    int             bidx[llama_dl::MAX_DEV] = {};   // part -> index into the backends
};

struct dl_devices {
    std::vector<ggml_backend_dev_t> devs;

    // index of the device holding t, or -1 if t's buffer cannot take async uploads from pinned memory
    int index_of(const ggml_tensor * t) {
        const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
        if (!buf || ggml_backend_buffer_is_host(buf)) {
            return -1;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev || buft != ggml_backend_dev_buffer_type(dev)) {
            return -1;
        }
        for (size_t i = 0; i < devs.size(); ++i) {
            if (devs[i] == dev) {
                return (int) i;
            }
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(dev, &props);
        if (!props.caps.async || !props.caps.events || devs.size() >= (size_t) llama_dl::MAX_DEV) {
            return -1;
        }
        devs.push_back(dev);
        return (int) devs.size() - 1;
    }
};

// how t's bytes go to the devices; false for a layout this loader leaves to the usual path
bool dl_describe(ggml_tensor * t, dl_devices & devs, dl_tensor & out) {
    out.t = t;
    llama_dl::layout & L = out.L;
    if (!ggml_backend_buffer_is_meta(t->buffer)) {
        const int b = devs.index_of(t);
        if (b < 0) {
            return false;
        }
        L.n_dev = 1;
        L.use[0] = true;
        out.dst[0]  = t;
        out.bidx[0] = b;
        return true;
    }
    const size_t n = ggml_backend_meta_buffer_n_parts(t->buffer);
    if (n == 0 || n > (size_t) llama_dl::MAX_DEV || !ggml_is_contiguous(t)) {
        return false;
    }
    const ggml_backend_meta_split_state ss = ggml_backend_meta_tensor_split_state(t);
    const size_t nbytes = ggml_nbytes(t);
    L.n_dev = (int) n;
    for (size_t j = 0; j < n; ++j) {
        out.dst[j] = ggml_backend_meta_tensor_part(t, j);
    }
    switch (ss.axis) {
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n; ++j) {
                L.use[j] = ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ss.ne[j] != 0;
                if (L.use[j] && (!out.dst[j] || ggml_nbytes(out.dst[j]) != nbytes || !ggml_is_contiguous(out.dst[j]))) {
                    return false;
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const int ax = (int) ss.axis;
            L.split = true;
            L.block = t->nb[ax + 1];
            if (L.block == 0 || nbytes % L.block != 0) {
                return false;
            }
            if (ss.n_segments == 1 && ss.nr[0] == 1) {
                for (size_t j = 0; j < n; ++j) {
                    const ggml_tensor * d = out.dst[j];
                    L.add((int) j, d && d->ne[ax] != 0 ? d->nb[ax + 1] : 0);
                }
            } else {
                // fused tensor: segment s repeats nr[s] times, each repeat is cut over the devices (same order as the meta buffer)
                const int64_t blck = ax == 0 ? ggml_blck_size(t->type) : 1;
                for (size_t s = 0; s < ss.n_segments; ++s) {
                    for (uint32_t r = 0; r < ss.nr[s]; ++r) {
                        for (size_t j = 0; j < n; ++j) {
                            if (ss.ne[s*n + j] % blck != 0) {
                                return false;
                            }
                            L.add((int) j, ss.ne[s*n + j]/blck * t->nb[ax]);
                        }
                    }
                }
            }
            if (L.used != L.block) {
                return false;
            }
            for (size_t j = 0; j < n; ++j) {
                const ggml_tensor * d = out.dst[j];
                if (L.use[j] && (!d || d->nb[ax + 1] != L.part[j] || ggml_nbytes(d) != L.part[j] * (nbytes / L.block) || !ggml_is_contiguous(d))) {
                    return false;
                }
            }
        } break;
        default:
            return false;
    }
    for (size_t j = 0; j < n; ++j) {
        if (L.use[j] && (out.bidx[j] = devs.index_of(out.dst[j])) < 0) {
            return false;
        }
    }
    return true;
}

} // namespace

bool llama_direct_load(const std::vector<llama_direct_load_item> & items_in, const std::vector<int> & fds_in,
        std::unordered_set<const ggml_tensor *> & loaded, size_t & loaded_bytes, const std::function<bool(size_t)> & progress,
        const std::function<void(bool)> & started) {
    loaded_bytes = 0;
#if !defined(__linux__)
    GGML_UNUSED(items_in); GGML_UNUSED(fds_in); GGML_UNUSED(loaded); GGML_UNUSED(progress); GGML_UNUSED(started);
    LLAMA_LOG_WARN("%s: direct load: only on Linux, using the usual loader\n", __func__);
    return true;
#else
    // 1. which tensors, and where their bytes go
    dl_devices devs;
    std::vector<dl_tensor>      tens;
    std::vector<llama_dl::item> items;
    size_t n_skipped     = 0;
    size_t skipped_bytes = 0;
    bool   split_left    = false;
    std::string first_skipped;
    {
        std::vector<size_t> order(items_in.size());
        for (size_t i = 0; i < order.size(); ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            return items_in[a].file != items_in[b].file ? items_in[a].file < items_in[b].file : items_in[a].offs < items_in[b].offs;
        });
        for (size_t i : order) {
            const auto & it = items_in[i];
            dl_tensor dt;
            if (it.file < 0 || it.file >= (int) fds_in.size() || !dl_describe(it.tensor, devs, dt)) {
                if (n_skipped++ == 0) {
                    first_skipped = ggml_get_name(it.tensor);
                }
                skipped_bytes += ggml_nbytes(it.tensor);
                split_left = split_left || ggml_backend_buffer_is_meta(it.tensor->buffer);
                continue;
            }
            tens.push_back(dt);
            items.push_back({it.file, it.offs, ggml_nbytes(it.tensor)});
        }
    }
    if (items.empty()) {
        return true;
    }

    // 2. the files, reopened with O_DIRECT
    const size_t align      = dl_env_size(getenv("LLAMA_DIRECT_LOAD_ALIGN"), 4096, 512, 1 << 20);
    const size_t chunk_size = dl_env_size(getenv("LLAMA_DIRECT_LOAD_CHUNK_MB"), 8, 1, 256) << 20;
    const size_t qd         = dl_env_size(getenv("LLAMA_DIRECT_LOAD_QD"), 8, 1, 64);
    if (chunk_size % align != 0) {
        LLAMA_LOG_WARN("%s: direct load: chunk size is not a multiple of the alignment, using the usual loader\n", __func__);
        return true;
    }
    // read each byte once: a run only spans the padding between tensors (less than one alignment block), so bytes of host
    // tensors or of tensors left to the usual path between two runs are not read here too; at most one block is read on
    // each side of a run
    const std::vector<llama_dl::chunk> chunks = llama_dl::plan_chunks(items, align, align, chunk_size, align);
    const size_t n_slots = std::min(2*qd, chunks.size());   // qd reads in flight, and up to qd chunks still uploading
    std::vector<int> fds(fds_in.size(), -1);
    auto close_fds = [&] {
        for (int & fd : fds) {
            if (fd >= 0) {
                close(fd);
                fd = -1;
            }
        }
    };
    for (const auto & it : items) {
        if (fds[it.file] >= 0) {
            continue;
        }
        const std::string path = "/proc/self/fd/" + std::to_string(fds_in[it.file]);
        fds[it.file] = open(path.c_str(), O_RDONLY | O_DIRECT);
        if (fds[it.file] < 0) {
            PASCAL_SKIPPED("0215", "O_DIRECT open failed");
            LLAMA_LOG_WARN("%s: direct load: O_DIRECT open failed (%s), using the usual loader\n", __func__, strerror(errno));
            close_fds();
            return true;
        }
    }

    // 3. pinned ring, a backend (its own stream) and events per device
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(devs.devs[0]);
    ggml_backend_buffer_t ring_buf = host_buft ? ggml_backend_buft_alloc_buffer(host_buft, n_slots*chunk_size + align) : nullptr;
    if (!ring_buf) {
        PASCAL_SKIPPED("0215", "no pinned host memory");
        LLAMA_LOG_WARN("%s: direct load: no pinned host memory, using the usual loader\n", __func__);
        close_fds();
        return true;
    }
    uint8_t * ring = (uint8_t *) GGML_PAD((uintptr_t) ggml_backend_buffer_get_base(ring_buf), align);

    size_t tensor_bytes = 0;
    for (const auto & it : items) {
        tensor_bytes += it.size;
    }

    {   // probe: the first chunk's first block must read with O_DIRECT (some file systems refuse it with EINVAL)
        const ssize_t r = pread(fds[chunks[0].file], ring, align, (off_t) chunks[0].off);
        if (r < 0) {
            PASCAL_SKIPPED("0215", "O_DIRECT read failed");
            LLAMA_LOG_WARN("%s: direct load: O_DIRECT read failed (%s), using the usual loader\n", __func__, strerror(errno));
            ggml_backend_buffer_free(ring_buf);
            close_fds();
            return true;
        }
    }

    const size_t nb = devs.devs.size();
    std::vector<ggml_backend_t>       backends(nb, nullptr);
    std::vector<ggml_backend_event_t> events(n_slots*nb, nullptr);
    std::vector<char>                 pending(n_slots*nb, 0);
    bool ok_setup = true;
    for (size_t b = 0; b < nb && ok_setup; ++b) {
        backends[b] = ggml_backend_dev_init(devs.devs[b], nullptr);
        ok_setup = backends[b] != nullptr;
        for (size_t s = 0; s < n_slots && ok_setup; ++s) {
            events[s*nb + b] = ggml_backend_event_new(devs.devs[b]);
            ok_setup = events[s*nb + b] != nullptr;
        }
    }
    auto cleanup = [&] {
        for (size_t i = 0; i < events.size(); ++i) {
            if (events[i]) {
                if (pending[i]) {
                    ggml_backend_event_synchronize(events[i]);
                }
                ggml_backend_event_free(events[i]);
            }
        }
        for (auto * be : backends) {
            if (be) {
                ggml_backend_synchronize(be);
                ggml_backend_free(be);
            }
        }
        ggml_backend_buffer_free(ring_buf);
        close_fds();
    };
    if (!ok_setup) {
        PASCAL_SKIPPED("0215", "no backend or events");
        LLAMA_LOG_WARN("%s: direct load: could not create a backend or events, using the usual loader\n", __func__);
        cleanup();
        return true;
    }

    // 4. read, and upload what each chunk holds
    if (started) {
        started(split_left);
    }
    const auto t0 = std::chrono::steady_clock::now();
    double wait_disk = 0.0;
    double wait_up   = 0.0;
    size_t read_bytes = 0;
    size_t done_bytes = 0;
    bool   cancelled  = false;
    std::exception_ptr failure;
    {
        llama_dl::ring_reader reader(fds, chunks, ring, chunk_size, n_slots, (int) std::min(qd, chunks.size()));
        auto release = [&](size_t c) {
            const size_t s = c % n_slots;
            const auto t = std::chrono::steady_clock::now();
            for (size_t b = 0; b < nb; ++b) {
                if (pending[s*nb + b]) {
                    ggml_backend_event_synchronize(events[s*nb + b]);
                    pending[s*nb + b] = 0;
                }
            }
            wait_up += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            reader.release(c);
        };
        try {
            for (size_t c = 0; c < chunks.size(); ++c) {
                const llama_dl::chunk & ch = chunks[c];
                const uint8_t * p = reader.wait(c, wait_disk);
                read_bytes += ch.len;
                const size_t s = c % n_slots;
                for (size_t i = ch.item_lo; i < ch.item_hi; ++i) {
                    const llama_dl::item & it = items[i];
                    const size_t lo = std::max(it.offs, ch.off);
                    const size_t hi = std::min(it.offs + it.size, ch.off + ch.len);
                    if (lo >= hi) {
                        continue;
                    }
                    if (hi - ch.off > reader.filled(c)) {
                        throw std::runtime_error(format("direct load: the file ends inside tensor '%s'", tens[i].t->name));
                    }
                    const dl_tensor & dt = tens[i];
                    const uint8_t * src = p + (lo - ch.off);
                    llama_dl::split_range(dt.L, lo - it.offs, hi - it.offs, [&](const llama_dl::copy & cp) {
                        const int b = dt.bidx[cp.dev];
                        if (cp.n == 1) {
                            ggml_backend_tensor_set_async(backends[b], dt.dst[cp.dev], src + cp.src, cp.dst, cp.size);
                        } else {
                            ggml_backend_tensor_set_2d_async(backends[b], dt.dst[cp.dev], src + cp.src, cp.dst, cp.size, cp.n,
                                    cp.dst_stride, cp.src_stride);
                        }
                        pending[s*nb + b] = 1;
                    });
                    done_bytes += hi - lo;
                }
                for (size_t b = 0; b < nb; ++b) {
                    if (pending[s*nb + b]) {
                        ggml_backend_event_record(events[s*nb + b], backends[b]);
                    }
                }
                if (c >= qd) {
                    release(c - qd);
                }
                if (progress && !progress(done_bytes)) {
                    cancelled = true;
                    break;
                }
            }
        } catch (...) {
            failure = std::current_exception();
        }
        // the reader's destructor stops its threads before the ring is freed; uploads in flight are waited for below
    }
    if (failure) {
        cleanup();
        std::rethrow_exception(failure);
    }
    for (size_t i = 0; i < events.size(); ++i) {
        if (pending[i]) {
            const auto t = std::chrono::steady_clock::now();
            ggml_backend_event_synchronize(events[i]);
            wait_up += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
            pending[i] = 0;
        }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    cleanup();
    if (cancelled) {
        return false;
    }

    PASCAL_FIRED("0215");
    PASCAL_FIRED_MODE("load-model", "auto");
    if (n_skipped > 0) {
        LLAMA_LOG_INFO("%s: direct load: %zu tensors (%.2f GB) go through the usual loader, the first is %s\n", __func__, n_skipped,
                skipped_bytes / 1e9, first_skipped.c_str());
    }
    for (const auto & dt : tens) {
        loaded.insert(dt.t);
        loaded_bytes += ggml_nbytes(dt.t);
    }
    LLAMA_LOG_INFO("%s: direct load: %.2f GB read for %.2f GB of tensors in %.2f s (%.2f GB/s), waited %.2f s on disk and "
            "%.2f s on uploads; %zu tensors to %zu GPU(s), %zu left to the usual loader; %zu reads of %zu MiB in flight\n", __func__,
            read_bytes / 1e9, tensor_bytes / 1e9, secs, secs > 0 ? read_bytes / 1e9 / secs : 0.0, wait_disk, wait_up,
            tens.size(), nb, n_skipped, qd, chunk_size >> 20);
    return true;
#endif
}

bool llama_direct_load_file(const char * fname, const std::vector<llama_direct_load_item> & items,
        std::unordered_set<const ggml_tensor *> & loaded, size_t & loaded_bytes, const std::function<bool(size_t)> & progress) {
    loaded_bytes = 0;
    if (items.empty()) {
        return true;
    }
#if defined(__linux__)
    struct file_guard {
        int fd;
        ~file_guard() { if (fd >= 0) { close(fd); } }
    } file { open(fname, O_RDONLY | O_CLOEXEC) };
    struct stat st;
    if (file.fd < 0 || fstat(file.fd, &st) != 0) {
        PASCAL_SKIPPED("0215", "cannot open the file");
        LLAMA_LOG_WARN("%s: direct load: cannot open %s (%s), using the usual loader\n", __func__, fname, strerror(errno));
        return true;
    }
    for (const auto & it : items) {
        if (it.offs + ggml_nbytes(it.tensor) > (size_t) st.st_size) {
            throw std::runtime_error(format("direct load: tensor '%s' ends past the end of %s, the file is incomplete", it.tensor->name, fname));
        }
    }
    return llama_direct_load(items, { file.fd }, loaded, loaded_bytes, progress);
#else
    GGML_UNUSED(fname);
    return llama_direct_load(items, {}, loaded, loaded_bytes, progress);
#endif
}

#if defined(__linux__)
namespace {
struct warm_range {
    int    fd;   // own duplicate, so the thread does not depend on the model
    size_t offs;
    size_t size;
};
std::mutex              g_warm_mutex;
std::vector<warm_range> g_warm;

// a mapping of its own, so freeing the model meanwhile is safe. One byte per page is read: madvise(WILLNEED) does next to nothing on ZFS.
// One thread on purpose: the disk is the limit, and more readers only delay the reads a running chat waits for (22 GB table, SATA SSDs:
// first answer at 44 tok/s with one reader, 21 with eight, full speed after the same time)
void warm_run(std::vector<warm_range> ranges) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const size_t win  = 64u << 20;
    for (const warm_range & r : ranges) {
        const size_t end = r.offs + r.size;
        for (size_t o = r.offs / page * page; o < end; o += win) {
            const size_t len = std::min(win, end - o);
            void * p = mmap(nullptr, len, PROT_READ, MAP_SHARED, r.fd, (off_t) o);
            if (p == MAP_FAILED) {
                break;
            }
            madvise(p, len, MADV_SEQUENTIAL);
            for (size_t k = 0; k < len; k += page) {
                (void) *((const volatile uint8_t *) p + k);
            }
            munmap(p, len);
        }
        close(r.fd);
    }
}
} // namespace
#endif

void llama_direct_load_warm_add(int fd, size_t offs, size_t size) {
#if defined(__linux__)
    const int own = dup(fd);
    if (own >= 0) {
        std::lock_guard<std::mutex> lock(g_warm_mutex);
        g_warm.push_back({own, offs, size});
    }
#else
    GGML_UNUSED(fd); GGML_UNUSED(offs); GGML_UNUSED(size);
#endif
}

void llama_direct_load_warm_start() {
#if defined(__linux__)
    std::vector<warm_range> ranges;
    {
        std::lock_guard<std::mutex> lock(g_warm_mutex);
        ranges.swap(g_warm);
    }
    if (ranges.empty()) {
        return;
    }
    size_t bytes = 0;
    for (const warm_range & r : ranges) {
        bytes += r.size;
    }
    LLAMA_LOG_INFO("%s: direct load: reading %.2f GB of host tensors into the page cache in the background\n", __func__, bytes / 1e9);
    std::thread(warm_run, std::move(ranges)).detach();
#endif
}

void llama_direct_load_hash_log(const std::vector<ggml_context *> & ctxs) {
    const char * v = getenv("LLAMA_LOAD_HASH");
    const int level = v ? atoi(v) : 0;
    if (level <= 0) {
        return;
    }
    std::vector<ggml_tensor *> ts;
    for (ggml_context * ctx : ctxs) {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (t->buffer && t->data) {
                ts.push_back(t);
            }
        }
    }
    std::sort(ts.begin(), ts.end(), [](const ggml_tensor * a, const ggml_tensor * b) { return strcmp(a->name, b->name) < 0; });
    auto fnv = [](uint64_t h, const void * p, size_t n) {   // FNV-1a style, 8 bytes per step
        const uint8_t * b = (const uint8_t *) p;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            memcpy(&w, b + i, 8);
            h = (h ^ w) * 1099511628211ull;
        }
        for (; i < n; ++i) {
            h = (h ^ b[i]) * 1099511628211ull;
        }
        return h;
    };
    uint64_t total = 1469598103934665603ull;
    size_t   bytes = 0;
    std::vector<uint8_t> buf;
    for (ggml_tensor * t : ts) {
        const size_t n = ggml_nbytes(t);
        buf.resize(n);
        ggml_backend_tensor_get(t, buf.data(), 0, n);
        const uint64_t h = fnv(1469598103934665603ull, buf.data(), n);
        total = fnv(fnv(total, t->name, strlen(t->name)), &h, sizeof(h));
        bytes += n;
        if (level >= 2) {
            LLAMA_LOG_INFO("%s: load hash %016" PRIx64 " %s\n", __func__, h, t->name);
        }
    }
    LLAMA_LOG_INFO("%s: load hash %016" PRIx64 " over %zu tensors, %.2f GB\n", __func__, total, ts.size(), bytes / 1e9);
}
