// Alex_C.T direct loader (0215) for the projector: writes a small projector with random bytes, loads it with
// LLAMA_DIRECT_LOAD=1 on one device and split over two, and compares every tensor on every device with the file.
// No GPU: the devices are memory of this process that is not host memory for ggml, and their uploads run as late as
// allowed (when an event or the stream is waited for), so a ring slot that is read again too early gives wrong bytes.

#if !defined(__linux__)
int main() { return 0; }
#else

#include "llama.h"
#include "mtmd.h"
#include "mtmd-impl.h"
#include "mtmd-model.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "../../../ggml/src/ggml-backend-impl.h"
#include "../../../src/pascal/load/llama-direct-load.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++fails; } } while (0)

//
// a device with late uploads
//

struct late_stream {
    std::deque<std::function<void()>> todo;
    size_t queued = 0;
    size_t done   = 0;

    void add(std::function<void()> f) {
        todo.push_back(std::move(f));
        queued++;
    }
    void run(size_t until) {
        while (done < until) {
            todo.front()();
            todo.pop_front();
            done++;
        }
    }
};

struct late_event {
    late_stream * stream = nullptr;
    size_t        pos    = 0;
};

static bool   g_no_pinned = false;   // the device has no host buffer type: the direct loader has to give up
static size_t g_async     = 0;       // bytes uploaded by the direct loader

static uint8_t * dst_of(ggml_tensor * t, size_t offs) { return (uint8_t *) t->data + offs; }

static ggml_backend_buffer_i late_buffer_iface() {
    ggml_backend_buffer_i i = {};
    i.free_buffer = [](ggml_backend_buffer_t b) { free(b->context); };
    i.get_base    = [](ggml_backend_buffer_t b) { return b->context; };
    i.set_tensor  = [](ggml_backend_buffer_t, ggml_tensor * t, const void * data, size_t offs, size_t size) { memcpy(dst_of(t, offs), data, size); };
    i.get_tensor  = [](ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offs, size_t size) { memcpy(data, (const uint8_t *) t->data + offs, size); };
    i.clear       = [](ggml_backend_buffer_t b, uint8_t v) { memset(b->context, v, b->size); };
    return i;
}

static ggml_backend_buffer_type_i late_buft_iface() {
    ggml_backend_buffer_type_i i = {};
    i.get_name      = [](ggml_backend_buffer_type_t) { return "LATE"; };
    i.alloc_buffer  = [](ggml_backend_buffer_type_t buft, size_t size) {
        void * p = aligned_alloc(64, GGML_PAD(size + 64, 64));
        memset(p, 0xEE, size);
        return ggml_backend_buffer_init(buft, late_buffer_iface(), p, size);
    };
    i.get_alignment = [](ggml_backend_buffer_type_t) { return (size_t) 64; };
    return i;
}

static ggml_backend_i late_backend_iface() {
    ggml_backend_i i = {};
    i.get_name         = [](ggml_backend_t) { return "LATE"; };
    i.free             = [](ggml_backend_t b) { delete (late_stream *) b->context; delete b; };
    i.set_tensor_async = [](ggml_backend_t b, ggml_tensor * t, const void * data, size_t offs, size_t size) {
        g_async += size;
        ((late_stream *) b->context)->add([=] { memcpy(dst_of(t, offs), data, size); });
    };
    i.set_tensor_2d_async = [](ggml_backend_t b, ggml_tensor * t, const void * data, size_t offs, size_t size, size_t n, size_t st, size_t sd) {
        g_async += n*size;
        ((late_stream *) b->context)->add([=] {
            for (size_t k = 0; k < n; ++k) {
                memcpy(dst_of(t, offs + k*st), (const uint8_t *) data + k*sd, size);
            }
        });
    };
    i.synchronize  = [](ggml_backend_t b) { auto * s = (late_stream *) b->context; s->run(s->queued); };
    i.event_record = [](ggml_backend_t b, ggml_backend_event_t e) {
        auto * s = (late_stream *) b->context;
        *(late_event *) e->context = { s, s->queued };
    };
    return i;
}

static ggml_backend_device_i late_dev_iface() {
    ggml_backend_device_i i = {};
    i.get_name        = [](ggml_backend_dev_t) { return "LATE"; };
    i.get_description = [](ggml_backend_dev_t) { return "late uploads"; };
    i.get_memory      = [](ggml_backend_dev_t, size_t * f, size_t * t) { *f = *t = (size_t) 1 << 30; };
    i.get_type        = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    i.get_props       = [](ggml_backend_dev_t, ggml_backend_dev_props * p) {
        *p = {};
        p->name = p->description = "LATE";
        p->type = GGML_BACKEND_DEVICE_TYPE_GPU;
        p->caps.async = p->caps.events = p->caps.host_buffer = true;
    };
    i.init_backend    = [](ggml_backend_dev_t dev, const char *) {
        static ggml_guid guid = { 0x41, 0x4c };
        return new ggml_backend { &guid, late_backend_iface(), dev, new late_stream };
    };
    i.get_buffer_type = [](ggml_backend_dev_t dev) { return (ggml_backend_buffer_type_t) dev->context; };
    i.get_host_buffer_type = [](ggml_backend_dev_t) { return g_no_pinned ? nullptr : ggml_backend_cpu_buffer_type(); };
    i.supports_op     = [](ggml_backend_dev_t, const ggml_tensor *) { return true; };
    i.supports_buft   = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) { return b->device == dev; };
    i.event_new       = [](ggml_backend_dev_t dev) { return new ggml_backend_event { dev, new late_event }; };
    i.event_free      = [](ggml_backend_dev_t, ggml_backend_event_t e) { delete (late_event *) e->context; delete e; };
    i.event_synchronize = [](ggml_backend_dev_t, ggml_backend_event_t e) {
        auto * ev = (late_event *) e->context;
        if (ev->stream) {
            ev->stream->run(ev->pos);
        }
    };
    return i;
}

struct late_device {
    ggml_backend_buffer_type buft;
    ggml_backend_device      dev;
    late_device() {
        dev  = { late_dev_iface(), nullptr, &buft };
        buft = { late_buft_iface(), &dev, nullptr };
    }
};

//
// the projector file
//

static const int64_t N_EMBD = 512, N_HEAD = 8, N_FF = 1376, N_PROJ = 768;
static const int     N_LAYER = 4;

static std::string path_in_tmp() {
    return (std::filesystem::temp_directory_path() / ("test-direct-load-projector-" + std::to_string(getpid()) + ".gguf")).string();
}

static void write_projector(const std::string & path, std::mt19937 & rng) {
    gguf_context_ptr g(gguf_init_empty());
    std::vector<ggml_context_ptr> ctxs;
    auto add = [&](const std::string & name, ggml_type type, std::vector<int64_t> ne) {
        size_t bytes = ggml_row_size(type, ne[0]);
        for (size_t i = 1; i < ne.size(); ++i) {
            bytes *= ne[i];
        }
        ctxs.emplace_back(ggml_init({ bytes + 2*ggml_tensor_overhead(), nullptr, false }));
        ggml_tensor * t = ggml_new_tensor(ctxs.back().get(), type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        for (size_t i = 0; i < bytes; ++i) {
            ((uint8_t *) t->data)[i] = (uint8_t) rng();
        }
        gguf_add_tensor(g.get(), t);
    };
    const float unit[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_val_str (g.get(), "general.architecture", "clip");
    gguf_set_val_bool(g.get(), "clip.has_vision_encoder", true);
    gguf_set_val_bool(g.get(), "clip.use_gelu", true);
    gguf_set_val_str (g.get(), "clip.projector_type", "qwen3vl_merger");
    gguf_set_val_u32 (g.get(), "clip.vision.embedding_length", N_EMBD);
    gguf_set_val_u32 (g.get(), "clip.vision.attention.head_count", N_HEAD);
    gguf_set_val_u32 (g.get(), "clip.vision.feed_forward_length", N_FF);
    gguf_set_val_u32 (g.get(), "clip.vision.block_count", N_LAYER);
    gguf_set_val_u32 (g.get(), "clip.vision.projection_dim", N_PROJ);
    gguf_set_val_f32 (g.get(), "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32 (g.get(), "clip.vision.image_size", 768);
    gguf_set_val_u32 (g.get(), "clip.vision.patch_size", 16);
    gguf_set_arr_data(g.get(), "clip.vision.image_mean", GGUF_TYPE_FLOAT32, unit, 3);
    gguf_set_arr_data(g.get(), "clip.vision.image_std",  GGUF_TYPE_FLOAT32, unit, 3);

    add("v.patch_embd.weight",    GGML_TYPE_F32, { 16, 16, 3, N_EMBD });
    add("v.patch_embd.weight.1",  GGML_TYPE_F32, { 16, 16, 3, N_EMBD });
    add("v.patch_embd.bias",      GGML_TYPE_F32, { N_EMBD });
    add("v.position_embd.weight", GGML_TYPE_F32, { N_EMBD, 48*48 });
    for (int il = 0; il < N_LAYER; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        const ggml_type type = il % 2 ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
        if (il < 2) {   // fused and separate attention weights are split in different ways
            add(p + "attn_qkv.weight", type, { N_EMBD, 3*N_EMBD });
            add(p + "attn_qkv.bias",   GGML_TYPE_F32, { 3*N_EMBD });
        } else {
            for (const char * x : { "q", "k", "v" }) {
                add(p + "attn_" + x + ".weight", type, { N_EMBD, N_EMBD });
                add(p + "attn_" + x + ".bias",   GGML_TYPE_F32, { N_EMBD });
            }
        }
        add(p + "attn_out.weight", type, { N_EMBD, N_EMBD });
        add(p + "attn_out.bias",   GGML_TYPE_F32, { N_EMBD });
        for (const char * x : { "ln1", "ln2" }) {
            add(p + x + ".weight", GGML_TYPE_F32, { N_EMBD });
            add(p + x + ".bias",   GGML_TYPE_F32, { N_EMBD });
        }
        add(p + "ffn_up.weight",   type, { N_EMBD, N_FF });
        add(p + "ffn_up.bias",     GGML_TYPE_F32, { N_FF });
        add(p + "ffn_down.weight", type, { N_FF, N_EMBD });
        add(p + "ffn_down.bias",   GGML_TYPE_F32, { N_EMBD });
    }
    add("v.post_ln.weight", GGML_TYPE_F32, { N_EMBD });
    add("v.post_ln.bias",   GGML_TYPE_F32, { N_EMBD });
    add("mm.0.weight", GGML_TYPE_Q8_0, { 4*N_EMBD, 4*N_EMBD });
    add("mm.0.bias",   GGML_TYPE_F32,  { 4*N_EMBD });
    add("mm.2.weight", GGML_TYPE_Q8_0, { 4*N_EMBD, N_PROJ });
    add("mm.2.bias",   GGML_TYPE_F32,  { N_PROJ });
    GGML_ASSERT(gguf_write_to_file(g.get(), path.c_str(), false));
}

// writes the file out and drops it from the page cache
static void drop_cache(const std::string & path) {
    const int fd = open(path.c_str(), O_RDONLY);
    fsync(fd);
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    close(fd);
}

static size_t cached_bytes(const std::string & path) {
    const size_t size = std::filesystem::file_size(path);
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    const int fd = open(path.c_str(), O_RDONLY);
    void * p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    std::vector<unsigned char> in((size + page - 1) / page);
    size_t n = 0;
    if (p != MAP_FAILED && mincore(p, size, in.data()) == 0) {
        for (unsigned char c : in) {
            n += c & 1;
        }
    }
    munmap(p, size);
    close(fd);
    return n * page;
}

static bool can_o_direct(const std::string & path) {
    const int fd = open(path.c_str(), O_RDONLY | O_DIRECT);
    if (fd < 0) {
        return false;
    }
    void * p = aligned_alloc(4096, 4096);
    const bool ok = pread(fd, p, 4096, 0) == 4096;
    free(p);
    close(fd);
    return ok;
}

//
// checks
//

static void compare(const mtmd_model & model, const std::string & path) {
    ggml_context * meta = nullptr;
    gguf_context_ptr g(gguf_init_from_file(path.c_str(), { true, &meta }));
    ggml_context_ptr meta_ptr(meta);
    FILE * f = fopen(path.c_str(), "rb");
    int n = 0, n_split = 0;
    std::vector<uint8_t> want, got;
    for (ggml_tensor * t = ggml_get_first_tensor(model.ctx_data.get()); t; t = ggml_get_next_tensor(model.ctx_data.get(), t)) {
        const int64_t id = gguf_find_tensor(g.get(), t->name);
        want.resize(ggml_nbytes(t));
        got.assign(want.size(), 0);
        fseek(f, (long) (gguf_get_data_offset(g.get()) + gguf_get_tensor_offset(g.get(), id)), SEEK_SET);
        CHECK(fread(want.data(), 1, want.size(), f) == want.size(), "read %s", t->name);
        ggml_backend_tensor_get(t, got.data(), 0, got.size());
        CHECK(got == want, "%s: wrong bytes", t->name);
        if (ggml_backend_buffer_is_meta(t->buffer)) {
            const bool mirrored = ggml_backend_meta_tensor_split_state(t).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
            for (size_t j = 0; mirrored && j < ggml_backend_meta_buffer_n_parts(t->buffer); ++j) {
                got.assign(want.size(), 0);
                ggml_backend_tensor_get(ggml_backend_meta_tensor_part(t, j), got.data(), 0, got.size());
                CHECK(got == want, "%s: wrong bytes on device %zu", t->name, j);
            }
            n_split += !mirrored;
        }
        ++n;
    }
    fclose(f);
    CHECK(n == gguf_get_n_tensors(g.get()), "%d of %d tensors loaded", n, (int) gguf_get_n_tensors(g.get()));
    printf("  %d tensors compared, %d of them split\n", n, n_split);
}

int main() {
    auto log = [](ggml_log_level level, const char * text, void *) {
        static bool shown = true;
        shown = level == GGML_LOG_LEVEL_CONT ? shown : level == GGML_LOG_LEVEL_ERROR || strstr(text, "direct load") || strstr(text, "load hash") || strstr(text, "0163");
        if (shown) {
            fputs(text, stderr);
        }
    };
    llama_log_set(log, nullptr);
    mtmd_log_set(log, nullptr);

    // small chunks and few reads in flight, so the ring slots are used many times
    setenv("LLAMA_DIRECT_LOAD", "1", 0);
    setenv("LLAMA_DIRECT_LOAD_CHUNK_MB", "1", 0);
    setenv("LLAMA_DIRECT_LOAD_QD", "2", 0);
    const bool on = llama_direct_load_enabled();

    std::mt19937 rng(42);
    const std::string path = path_in_tmp();
    write_projector(path, rng);
    drop_cache(path);
    const size_t size     = std::filesystem::file_size(path);
    const bool   direct   = on && can_o_direct(path);
    const bool   can_drop = cached_bytes(path) < size / 10;
    printf("projector of %.1f MB, O_DIRECT %s\n", size / 1e6, direct ? "on" : "off");

    late_device d0, d1;
    ggml_backend_dev_t devs[2] = { &d0.dev, &d1.dev };
    ggml_backend_buffer_type_t one = &d0.buft;
    ggml_backend_buffer_type_t two = ggml_backend_dev_buffer_type(mtmd_lp163_meta_device(devs, 2));

    for (const auto & [name, buft, no_pinned] : { std::make_tuple("one device", one, false), std::make_tuple("two devices", two, false),
                                                  std::make_tuple("fallback", two, true) }) {
        printf("%s\n", name);
        g_no_pinned = no_pinned;
        g_async     = 0;
        drop_cache(path);
        mtmd_models m = mtmd_model_load(path.c_str(), {}, buft);
        const size_t cached = cached_bytes(path);
        printf("  %.1f MB uploaded from the ring, %.1f MB in the page cache\n", g_async / 1e6, cached / 1e6);
        CHECK((g_async > 0) == (direct && !no_pinned), "%s: the wrong loader ran", name);
        if (direct && !no_pinned && can_drop) {
            CHECK(cached <= 2u << 20, "%s: %zu bytes went through the page cache", name, cached);
        }
        compare(*m.v, path);
    }
    g_no_pinned = false;

    if (on) {   // an incomplete file and a cancelled load are errors
        auto throws = [&](const mtmd_model_params & params) {
            try {
                mtmd_model_load(path.c_str(), params, two);
            } catch (const std::exception & e) {
                printf("  %s\n", e.what());
                return true;
            }
            return false;
        };
        mtmd_model_params cancel;
        cancel.progress_callback = [](float p, void *) { return p < 0.5f; };
        printf("cancelled, then incomplete\n");
        CHECK(throws(cancel), "a cancelled load did not stop");
        std::filesystem::resize_file(path, size - 4096);
        CHECK(throws({}), "an incomplete file was loaded");
    }
    unlink(path.c_str());
    if (fails) {
        fprintf(stderr, "%d checks failed\n", fails);
        return 1;
    }
    printf("direct load of the projector: all checks passed\n");
    return 0;
}
#endif
