#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <array>                // local patch 0170b
#include <unordered_map>   // local patch 0090
#include <unordered_set>   // local patch 0188b
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>   // local patch 0169
#include <chrono>               // local patch 0170
#include <condition_variable>   // local patch 0170
#include <thread>               // local patch 0170
#include <functional>           // local patch 0170b
#include <unordered_map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (simple_devs[i]);
            description += ggml_backend_dev_description(simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ false, // Not implemented.
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    if (op->op == GGML_OP_SAGE_ATTN || op->op == GGML_OP_SOL_ATTN) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
        [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_dev_is_meta(dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx      = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_backend_meta_device_context * meta_buft_dev_ctx = (const ggml_backend_meta_device_context *) dev_buft->context;
    if (meta_dev_ctx->simple_devs.size() != meta_buft_dev_ctx->simple_devs.size()) {
        return false;
    }
    for (size_t i = 0; i < meta_dev_ctx->simple_devs.size(); i++) {
        if (meta_dev_ctx->simple_devs[i] != meta_buft_dev_ctx->simple_devs[i]) {
            return false;
        }
    }
    return true;
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ nullptr,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

static size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    return meta_dev_ctx->simple_devs.size();
}

static ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    GGML_ASSERT(ggml_backend_dev_is_meta(meta_dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) meta_dev->context;
    GGML_ASSERT(index < meta_dev_ctx->simple_devs.size());
    return meta_dev_ctx->simple_devs[index];
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts) : simple_bufts(std::move(simple_bufts)) {
        name = "Meta(";
        for (size_t i = 0; i < simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

static size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

static ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    GGML_ASSERT(ggml_backend_buft_is_meta(meta_buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    GGML_ASSERT(index < meta_buft_ctx->simple_bufts.size());
    return meta_buft_ctx->simple_bufts[index];
}

// local patch 0187e: a meta buffer of n bytes takes n bytes on every simple device, so what fits is bounded by the
// smallest free memory of them
size_t ggml_backend_meta_buft_min_free(ggml_backend_buffer_type_t buft) {
    if (buft == nullptr || !ggml_backend_buft_is_meta(buft)) {
        return SIZE_MAX;
    }
    size_t min_free = SIZE_MAX;
    for (size_t i = 0; i < ggml_backend_meta_buft_n_bufts(buft); i++) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_meta_buft_simple_buft(buft, i));
        if (dev == nullptr) {
            continue;
        }
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        if (total > 0) {
            min_free = std::min(min_free, free);
        }
    }
    return min_free;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        if (!ggml_backend_buft_is_host(ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    static std::map<ggml_backend_dev_t, struct ggml_backend_buffer_type> meta_bufts;
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    {
        auto it = meta_bufts.find(dev);
        if (it != meta_bufts.end()) {
            return &it->second;
        }
    }

    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_meta_buffer_type_context * buft_ctx = new ggml_backend_meta_buffer_type_context(simple_bufts);

    struct ggml_backend_buffer_type meta_buft = {
        /*iface  =*/ ggml_backend_meta_buffer_type_iface,
        /*device =*/ dev,
        /*ctx    =*/ buft_ctx,
    };
    auto result = meta_bufts.emplace(dev, meta_buft);
    return &result.first->second;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
// identifies the tensor state a shadow was built from. Graph rebuilds recycle
// tensor structs at the same addresses, so pointer identity alone cannot prove a
// cached shadow still describes the tensor.
struct ggml_backend_meta_shadow_fp {
    const void *  data;
    const void *  view_src;
    size_t        view_offs;
    int64_t       ne[GGML_MAX_DIMS];
    size_t        nb[GGML_MAX_DIMS];
    int32_t       op;
    int32_t       type;

    static ggml_backend_meta_shadow_fp of(const ggml_tensor * t) {
        ggml_backend_meta_shadow_fp fp = {};
        fp.data      = t->data;
        fp.view_src  = t->view_src;
        fp.view_offs = t->view_offs;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            fp.ne[i] = t->ne[i];
            fp.nb[i] = t->nb[i];
        }
        fp.op   = (int32_t) t->op;
        fp.type = (int32_t) t->type;
        return fp;
    }

    bool operator==(const ggml_backend_meta_shadow_fp & o) const {
        return memcmp(this, &o, sizeof(*this)) == 0;
    }
};

struct ggml_backend_meta_shadow_entry {
    std::vector<ggml_tensor *> tensors;
    ggml_backend_meta_shadow_fp fp;
};

struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    std::map<const ggml_tensor *, ggml_backend_meta_shadow_entry> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}

    void reset() {
        for (ggml_context_ptr & ctx : ctxs) {
            ggml_reset(ctx.get());
        }
        simple_tensors.clear();
    }
};

// bumped whenever the allocator (re-)initializes any graph tensor; cached plans
// re-check their node fingerprints when it moves
static std::atomic<uint64_t> g_meta_alloc_epoch{1};

// split ladder probe (ggml_backend_meta_probe_begin/end): while on, a tensor computed on one device (split state NONE)
// that meets a source split over the devices, or one on another device, does not abort. The probe records the names of
// the statically allocated one-device tensors it came from and goes on with a MIRRORED placeholder, so a caller can try
// a placement and learn which one-device tensors the graph cannot keep on one device. Its end clears the split-state
// cache and graph shadows of every compute buffer (g_meta_probe_epoch), so nothing the placeholders produced outlives it.
static std::atomic<bool>     g_meta_probe_on{false};
static std::atomic<uint64_t> g_meta_probe_epoch{0};
static std::mutex            g_meta_probe_mtx;
static std::set<std::string> g_meta_probe_hits;
static std::vector<std::string> g_meta_probe_result;

struct ggml_backend_meta_buffer_context {
    // Most tensors are stored statically in their own buffer. Graph tensors and
    // external views get per-graph shadow containers keyed by cgraph uid: a
    // container starts empty when its graph's plan is built, fills during the
    // decomposition sweep, and dies whole on eviction. Shadows reference other
    // shadows, so their lifetime must be the whole graph - per-entry replacement
    // leaves dangling source pointers.
    ggml_backend_meta_simple_tensor_container stc_static;

    static constexpr size_t N_GRAPH_STCS = 24;
    std::vector<std::pair<uint64_t, std::unique_ptr<ggml_backend_meta_simple_tensor_container>>> stc_graphs;
    ggml_backend_meta_simple_tensor_container * stc_active = nullptr; // sticky for post-compute readbacks

    ggml_init_params stc_params = {};
    int n_simple = 0;

    std::vector<ggml_backend_buffer_ptr> bufs;

    ggml_backend_meta_simple_tensor_container * find_graph_stc(uint64_t uid) {
        for (size_t i = 0; i < stc_graphs.size(); i++) {
            if (stc_graphs[i].first == uid) {
                // move to the back: eviction takes from the front
                auto e = std::move(stc_graphs[i]);
                stc_graphs.erase(stc_graphs.begin() + i);
                stc_graphs.push_back(std::move(e));
                return stc_graphs.back().second.get();
            }
        }
        return nullptr;
    }

    // local patch 0185: hand a graph's shadow container to the graph's next generation (new uid, same caller graph
    // object), so the rebuild refills the same arena in the same order and the shadows keep their addresses
    bool relabel_graph_stc(uint64_t uid_old, uint64_t uid_new) {
        if (uid_old == uid_new || find_graph_stc(uid_new) != nullptr) {
            return false;
        }
        for (auto & e : stc_graphs) {
            if (e.first == uid_old) {
                e.first = uid_new;
                return true;
            }
        }
        return false;
    }

    ggml_backend_meta_simple_tensor_container * create_graph_stc(uint64_t uid) {
        ggml_backend_meta_simple_tensor_container * stc = find_graph_stc(uid);
        if (stc != nullptr) {
            stc->reset();
            return stc;
        }
        if (stc_graphs.size() >= N_GRAPH_STCS) {
            auto victim = std::move(stc_graphs.front());
            stc_graphs.erase(stc_graphs.begin());
            if (stc_active == victim.second.get()) {
                stc_active = nullptr;
            }
            victim.second->reset();
            stc_graphs.emplace_back(uid, std::move(victim.second));
        } else {
            stc_graphs.emplace_back(uid,
                    std::make_unique<ggml_backend_meta_simple_tensor_container>(stc_params, n_simple));
        }
        return stc_graphs.back().second.get();
    }

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    // local patch 0057: hash map (only find / operator[] / try_emplace / clear are used, never iteration order)
    struct split_state_key_hash {
        size_t operator()(const std::pair<const ggml_tensor *, bool> & k) const noexcept {
            return std::hash<const void *>()(k.first) ^ (size_t) k.second; // tensors are aligned: bit 0 is free
        }
    };
    std::unordered_map<std::pair<const ggml_tensor *, bool>, std::pair<ggml_backend_meta_split_state, char[nbtc]>, split_state_key_hash>
        split_state_cache;

    int debug;

    uint64_t probe_epoch = g_meta_probe_epoch.load(std::memory_order_relaxed);   // split ladder probe

    // a probe ended since this buffer last resolved a split state: drop what the probe's placeholders produced
    void check_probe_epoch() {
        const uint64_t e = g_meta_probe_epoch.load(std::memory_order_relaxed);
        if (e != probe_epoch) {
            probe_epoch = e;
            split_state_cache.clear();
            for (auto & g : stc_graphs) {
                g.second->reset();
            }
            stc_active = nullptr;
        }
    }

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            const ggml_init_params & params_compute,
            int n_simple,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)),
              stc_params(params_compute),
              n_simple(n_simple) {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    // lookup-or-place semantics for split-state resolution
    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor) {
        if (stc_active == nullptr || stc_static.simple_tensors.find(tensor) != stc_static.simple_tensors.end()) {
            return stc_static;
        }
        return *stc_active;
    }
};

static void lp169_drop_fwd(ggml_backend_buffer_t buffer);
static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    lp169_drop_fwd(buffer); // local patch 0169
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, const ggml_tensor * tensor);

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_LOG_ERROR("%s: tensor '%s' op=%s buffer=%s view_src='%s'\n", __func__,
                tensor->name, ggml_op_name(tensor->op),
                tensor->buffer ? ggml_backend_buffer_name(tensor->buffer) : "(null)",
                tensor->view_src ? tensor->view_src->name : "(none)");
    }
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    // static tensors are created once and never recycled
    {
        auto it = buf_ctx->stc_static.simple_tensors.find(tensor);
        if (it != buf_ctx->stc_static.simple_tensors.end()) {
            return it->second.tensors[index];
        }
    }

    // graph tensors live in the active graph's shadow container, bound by the
    // current compute (sticky afterwards for result readbacks). Entries are only
    // created here, never replaced: plan-level fingerprint validation catches
    // recycled tensor structs before the container is trusted.
    ggml_backend_meta_simple_tensor_container * stc = buf_ctx->stc_active;
    if (stc == nullptr) {
        // reserve and warmup paths resolve shadows before any compute binds a
        // graph container; give them the uid-0 scratch container
        stc = buf_ctx->create_graph_stc(0);
        buf_ctx->stc_active = stc;
    }

    auto it = stc->simple_tensors.find(tensor);
    if (it != stc->simple_tensors.end() && !(it->second.fp == ggml_backend_meta_shadow_fp::of(tensor))) {
        // recycled tensor struct: the stored shadow describes an older incarnation.
        // The graph that owned it rebuilds anyway - its plan fingerprints changed.
        stc->simple_tensors.erase(it);
        it = stc->simple_tensors.end();
    }
    if (it == stc->simple_tensors.end()) {
        if (ggml_backend_meta_buffer_init_tensor_impl(*stc, tensor) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }
        it = stc->simple_tensors.find(tensor);
        if (it == stc->simple_tensors.end()) {
            return nullptr;
        }
    }
    return it->second.tensors[index];
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

// local patch 0188b: the split state of a tensor is computed from the split states of its sources (src[], view_src),
// recursively. ggml_backend_meta_buffer_init_tensor fills the cache in allocation order so that the recursion is one level
// deep. A cache entry is lost when the cache of its buffer is cleared (0007: a tensor whose bytes and split state changed);
// a graph that is not allocated again then resolves its tensors lazily through the whole ancestor chain, which can be
// thousands of nodes and overflow the stack. With the 0188 shared arena, the slot graphs share one compute buffer and one
// cache, so the (re)allocation of one slot clears the entries of the others. The sources are now resolved first,
// iteratively in post-order, so the recursion stays shallow whatever the cache holds.
static std::atomic<uint64_t> g_meta_ss_clears{0};

// split ladder fix: an element-wise op (ADD, SUB, MUL, DIV) of a tensor split on axis a and a MIRRORED operand that spans
// the same extent on axis a (gated attention: a split attention output times a mirrored gate). Each device then uses its
// own slice of the mirrored operand, a view at that device's offset on axis a (the per-device strides stay those of the
// mirrored copy, as for the 0153 views). Returns a, or -1 when src i of tensor is not such an operand.
static bool ggml_backend_meta_is_elementwise_bin(const ggml_tensor * tensor) {
    return tensor->op == GGML_OP_ADD || tensor->op == GGML_OP_SUB || tensor->op == GGML_OP_MUL || tensor->op == GGML_OP_DIV;
}

static int ggml_backend_meta_sliced_operand_axis(const ggml_tensor * tensor, int i,
        const ggml_backend_meta_split_state & ss_split, const ggml_backend_meta_split_state & ss_src) {
    if (!ggml_backend_meta_is_elementwise_bin(tensor) || i > 1 || tensor->src[i] == nullptr) {
        return -1;
    }
    const int a = ss_split.axis;
    if (a < 0 || a >= GGML_MAX_DIMS || ss_split.n_segments != 1 || ss_split.nr[0] != 1 ||
            ss_src.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return -1;
    }
    const ggml_tensor * s = tensor->src[i];
    return s->ne[a] > 1 && s->ne[a] == tensor->ne[a] ? a : -1;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync);

static bool lp188_ss_cold(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
        return false;
    }
    const ggml_backend_meta_buffer_context * buf_ctx = (const ggml_backend_meta_buffer_context *) t->buffer->context;
    const auto it = buf_ctx->split_state_cache.find(std::make_pair(t, true));
    return it == buf_ctx->split_state_cache.end() || memcmp(it->second.second, (const char *) t, sizeof(it->second.second)) != 0;
}

static const ggml_tensor * lp188_ss_edge(const ggml_tensor * t, int e) {   // the edges that calculate_split_state follows
    const ggml_tensor * c = e < GGML_MAX_SRC ? t->src[e] : t->view_src;
    return c == t ? nullptr : c;
}

static void lp188_ss_prewarm(ggml_backend_meta_simple_tensor_container & stc, const ggml_tensor * root) {
    bool any = false;
    for (int e = 0; e <= GGML_MAX_SRC && !any; e++) {
        any = lp188_ss_cold(lp188_ss_edge(root, e));
    }
    if (!any) {
        return;   // the common case: allocation order, every source is cached
    }
    std::vector<std::pair<const ggml_tensor *, int>> st;
    std::unordered_set<const ggml_tensor *> seen;
    for (int pass = 0; pass < 64; pass++) {
        st.clear();
        seen.clear();
        st.emplace_back(root, 0);
        bool restart = false;
        while (!st.empty() && !restart) {
            const size_t k = st.size() - 1;
            const ggml_tensor * t = st[k].first;
            if (st[k].second <= GGML_MAX_SRC) {
                const ggml_tensor * c = lp188_ss_edge(t, st[k].second++);
                if (lp188_ss_cold(c) && seen.insert(c).second) {
                    st.emplace_back(c, 0);
                }
                continue;
            }
            st.pop_back();
            if (t == root) {
                break;   // the caller computes the root itself
            }
            const uint64_t clears = g_meta_ss_clears.load(std::memory_order_relaxed);
            ggml_backend_meta_get_split_state(stc, t, /*assume_sync =*/ true);
            // a cleared cache drops what this pass resolved: walk again from the root
            restart = g_meta_ss_clears.load(std::memory_order_relaxed) != clears;
        }
        if (!restart) {
            return;
        }
    }
}

// split ladder probe: the names of the statically allocated (weight / cache) one-device tensors that src feeds from
static void ggml_backend_meta_probe_record(const ggml_tensor * src) {
    std::vector<const ggml_tensor *> st = {src};
    std::unordered_set<const ggml_tensor *> seen;
    std::vector<std::string> found;
    while (!st.empty()) {
        const ggml_tensor * t = st.back();
        st.pop_back();
        if (t == nullptr || !seen.insert(t).second) {
            continue;
        }
        const bool is_static = t->buffer != nullptr && ggml_backend_buffer_is_meta(t->buffer) &&
            ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && t->view_src == nullptr;
        if (is_static) {
            if (ggml_backend_meta_get_split_state(t, /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                found.emplace_back(t->name);
            }
            continue;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (t->src[i] != t) {
                st.push_back(t->src[i]);
            }
        }
        st.push_back(t->view_src);
    }
    std::lock_guard<std::mutex> lock(g_meta_probe_mtx);
    for (auto & n : found) {
        g_meta_probe_hits.insert(std::move(n));
    }
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    if (ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // only compute buffers can hold what a probe's placeholders produced; a weight or cache keeps the split state
        // it was allocated with (its callback is not asked again)
        buf_ctx->check_probe_epoch();
    }

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        bool any_src = false;
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            any_src = true;
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (!any_src) {
            // source-free generators (e.g. arange) produce the same data everywhere
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN && g_meta_probe_on.load(std::memory_order_relaxed)) {
            // probe: a one-device source that met a split one is named; the placeholder is dropped at the probe's end
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] != nullptr && tensor->src[i] != tensor && src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    ggml_backend_meta_probe_record(tensor->src[i]);
                }
            }
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {   // debug (0153 bring-up): name the op before aborting
            GGML_LOG_ERROR("meta split UNKNOWN: op %s name %s scalar_only %d\n", ggml_op_name(tensor->op), tensor->name, (int) scalar_only);
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i]) {
                    GGML_LOG_ERROR("   src%zu %s %s axis %d ne_dev %lld/%lld\n", i, ggml_op_name(tensor->src[i]->op), tensor->src[i]->name,
                                   (int) src_ss[i].axis, (long long) src_ss[i].ne[0], (long long) src_ss[i].ne[1]);
                }
            }
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        // split x mirrored of the same extent on the split axis: the result is split like the split operand, and each
        // device reads its own slice of the mirrored one (ggml_backend_meta_sliced_operand_axis, init_tensor_impl)
        if (tensor->src[2] == nullptr) {
            for (int k = 0; k < 2; k++) {
                if (ggml_backend_meta_sliced_operand_axis(tensor, 1 - k, src_ss[k], src_ss[1 - k]) >= 0 &&
                        tensor->ne[src_ss[k].axis] == tensor->src[k]->ne[src_ss[k].axis]) {
                    return src_ss[k];
                }
            }
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return src_ss[0];
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int axis = src_ss[0].axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                const size_t span = tensor->nb[dim]*tensor->ne[dim];
                const bool span_full   = span == nb_next;
                const bool span_repeat = src_ss[0].n_segments == 1 && span*src_ss[0].nr[0] == nb_next;
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || !(span_full || span_repeat)) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                ggml_backend_meta_split_state ret = src_ss[0];
                ret.axis = ggml_backend_meta_split_axis(dim);
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[6] == nullptr || src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[7] == nullptr || src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        GGML_ASSERT(tensor->src[6] == nullptr || src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(tensor->src[7] == nullptr || src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        // replay (src 6..9): the pending k, v and gates/betas are split by heads like k, v and g, n_rep is per seq
        const bool replay = tensor->src[6] != nullptr;
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 6; replay && i < 10; i++) {
                GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return src_ss[0];
        }
        if (replay) {
            GGML_ASSERT(src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_1);
            GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    // local patch 0153: a VIEW that only trims the tail of an axis-0 split keeps exact per-device sizes
    bool lp153_exact = false;
    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        lp153_exact = false;
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[GGML_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        std::vector<ggml_backend_meta_split_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            src_ss[i] = ggml_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true);
            // zero-sized sources carry no data to split; treat them as mirrored so ops
            // that pad or concat them (e.g. the sampling dummy row) classify cleanly
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN && ggml_nelements(tensor->src[i]) == 0) {
                src_ss[i] = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        // split ladder probe: the rule the NONE check below applies, over every source (the check stops at the first
        // split source, so a one-device source after it would reach the op's own rule): a one-device source may meet
        // only MIRRORED sources and sources on the same device. Strict on purpose: a tensor the probe names stays
        // mirrored, which is the placement without the ladder.
        if (g_meta_probe_on.load(std::memory_order_relaxed)) {
            bool any_none = false;
            bool clash    = false;
            ggml_backend_meta_split_state ref = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    if (!any_none) {
                        ref = src_ss[i];
                        any_none = true;
                    } else if (!split_states_equal(src_ss[i], ref)) {
                        clash = true;
                    }
                } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    clash = true;
                }
            }
            if (any_none && clash) {
                for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                    if (tensor->src[i] != nullptr && tensor->src[i] != tensor && src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                        ggml_backend_meta_probe_record(tensor->src[i]);
                    }
                }
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};   // placeholder, dropped at the probe's end
            }
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        ggml_backend_meta_split_state single_dev_ss = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = src_ss[i];
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            GGML_ASSERT(all_axes_none_or_mirrored);
            if (tensor->flags & GGML_TENSOR_FLAG_BCAST) {
                return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
            }
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } else if (tensor->op == GGML_OP_CPY) {
                // a cast is a copy into itself
                GGML_ASSERT(tensor->src[1] == tensor || src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET_ROWS) {
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            } else if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_ACC) {
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            }
            return single_dev_ss;
        }

        ggml_backend_meta_split_state split_state;
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->view_src != nullptr) {
                    // full-tensor view created with ggml_view_tensor, transparent for the split state
                    split_state = ggml_backend_meta_get_split_state(stc, tensor->view_src, assume_sync);
                } else {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                }
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
                {   // local patch 0153
                    const ggml_tensor * vs = tensor->src[0];
                    bool trim = vs != nullptr && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[0].n_segments == 1 &&
                        src_ss[0].nr[0] == 1 && tensor->view_offs == 0 && vs->view_src == nullptr && tensor->ne[0] < vs->ne[0] &&
                        split_state.axis == GGML_BACKEND_SPLIT_AXIS_0;
                    for (int d = 0; trim && d < GGML_MAX_DIMS; d++) {
                        trim = tensor->nb[d] == vs->nb[d] && (d == 0 || tensor->ne[d] == vs->ne[d]);
                    }
                    // padding trims only: the cut lies inside the last device's share and is under 1/8 of it. A view that
                    // takes a fused part (e.g. the gate half of gate_up, interleaved per device) keeps the proportional rule.
                    if (trim) {
                        const int64_t last = src_ss[0].ne[n_bufs - 1];
                        const int64_t cut  = vs->ne[0] - tensor->ne[0];
                        trim = last > 0 && cut > 0 && cut*8 < last;
                    }
                    if (trim) {
                        int64_t left = tensor->ne[0];
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t take = std::min<int64_t>(src_ss[0].ne[j], left);
                            split_state.ne[j] = take;
                            left -= take;
                        }
                        split_state.n_segments = 1;
                        split_state.nr[0]      = 1;
                        lp153_exact = left == 0;
                    }
                }
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                split_state = handle_get_rows(src_ss);
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARGSORT:
            case GGML_OP_TOP_K: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_QUANTIZE_I8_CONVROT: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (!lp153_exact && split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {   // 0153: exact tail-trim sizes stay
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            GGML_ASSERT(split_state.ne[j] % div == 0);
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    const std::pair key = std::make_pair(tensor, assume_sync);
    {   // local patch 0188b: resolve the sources first, iteratively, when this entry has to be computed
        const auto it0 = buf_ctx->split_state_cache.find(key);
        if (it0 == buf_ctx->split_state_cache.end() || memcmp(it0->second.second, (const char *) tensor, sizeof(it0->second.second)) != 0) {
            lp188_ss_prewarm(stc, tensor);
        }
    }
    auto it = buf_ctx->split_state_cache.find(key);
    if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
        // local patch 0007: a tensor whose bytes changed (e.g. the MTP draft input, 1 token while drafting / 3 while verifying)
        // used to wipe the WHOLE cache, so every split state was recomputed ~twice per decode step. Recompute just this one:
        // if its split state is exactly unchanged, every other entry (a function of its own bytes + its srcs' states) is still
        // valid, so only refresh this entry. Otherwise, or if the recursion touched the cache, clear everything as before.
        const ggml_backend_meta_split_state ss_old = it->second.first;
        const ggml_backend_meta_split_state ss_new = calculate_split_state();
        it = buf_ctx->split_state_cache.find(key);
        bool same = it != buf_ctx->split_state_cache.end() && ss_new.axis == ss_old.axis && ss_new.n_segments == ss_old.n_segments;
        for (size_t s = 0; same && s < ss_new.n_segments; s++) {
            same = ss_new.nr[s] == ss_old.nr[s];
            for (size_t j = 0; same && j < n_bufs; j++) {
                same = ss_new.ne[s*n_bufs + j] == ss_old.ne[s*n_bufs + j];
            }
        }
        if (same) {
            memcpy(it->second.second, (const char *) tensor, sizeof(it->second.second));
        } else {
            buf_ctx->split_state_cache.clear();
            g_meta_ss_clears.fetch_add(1, std::memory_order_relaxed);   // local patch 0188b
            it = buf_ctx->split_state_cache.end();
        }
    }

    if (it == buf_ctx->split_state_cache.end()) {
        // local patch 0057: compute first (the recursion may insert or clear entries), then insert once and keep the iterator
        const ggml_backend_meta_split_state ss_calc = calculate_split_state();
        it = buf_ctx->split_state_cache.try_emplace(key).first;
        it->second.first = ss_calc;
        memcpy(it->second.second, tensor, sizeof(it->second.second));
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                GGML_ASSERT(split_state.n_segments == 1);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                const ggml_backend_meta_split_state & ss = buf_ctx->split_state_cache[key].first;
                ne_info += std::to_string(ss.ne[j]) + "x" + std::to_string(ss.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(buf_ctx->split_state_cache[key].first.axis), ne_info.c_str());
        }
    }

    if (buf_ctx->debug > 0) {
        it = buf_ctx->split_state_cache.try_emplace(key).first; // the debug dump recursed; same as the old operator[]
    }
    ggml_backend_meta_split_state ret = it->second.first; // local patch 0057: no second lookup
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_is_view(tensor) && ggml_backend_buffer_is_host(tensor->view_src->buffer);
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    return ggml_backend_meta_get_split_state(buf_ctx->get_simple_tensor_container(tensor), tensor, assume_sync);
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, const ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;

    std::vector<ggml_tensor *> simple_tensors;
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = stc.ctxs[j].get();
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ne[k] = tensor->ne[k];
            nb[k] = tensor->nb[k];
        }

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        } else if (split_dim == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                ne[i] = 0;
                nb[i] = 0;
            }
        }

        // local patch 0153 (lp153c): a VIEW with the strides of its meta source takes each device's strides from that device's
        // source part. Same values as the proportional rescale for proportional splits; correct for exact padding trims
        // (scaled strides there read every row after the first from the wrong place -> NaN logits in batched decode).
        if (tensor->op == GGML_OP_VIEW && tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer) &&
                split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            bool same = true;
            for (int i = 0; same && i < GGML_MAX_DIMS; i++) {
                same = tensor->nb[i] == tensor->view_src->nb[i];
            }
            const ggml_tensor * vp = same ? ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j) : nullptr;
            if (vp != nullptr) {
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (tensor->nb[i] > tensor->nb[split_dim]) {
                        nb[i] = vp->nb[i];
                    }
                }
            }
        }
        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        if (t_ij == nullptr) {
            GGML_LOG_ERROR("%s: shadow container exhausted for tensor '%s'\n", __func__, tensor->name);
            return GGML_STATUS_ALLOC_FAILED;
        }
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const ggml_tensor * view_src = tensor->src[0] != nullptr ? tensor->src[0] : tensor->view_src;
                const int split_dim_view_src = ggml_backend_meta_get_split_state(view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= view_src->nb[split_dim_view_src];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
                // split x mirrored (see ggml_backend_meta_sliced_operand_axis): this device's slice of the mirrored operand
                const int a = split_dim >= 0 && split_dim < GGML_MAX_DIMS && ggml_backend_meta_is_elementwise_bin(tensor) ?
                    ggml_backend_meta_sliced_operand_axis(tensor, i, split_state,
                        ggml_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true)) : -1;
                ggml_tensor * full = t_ij->src[i];
                if (a >= 0 && full != nullptr && full->ne[a] != ne[a]) {
                    int64_t off = 0;
                    for (size_t k = 0; k < j; k++) {
                        off += split_state.ne[k];
                    }
                    int64_t vne[GGML_MAX_DIMS];
                    for (int d = 0; d < GGML_MAX_DIMS; d++) {
                        vne[d] = full->ne[d];
                    }
                    vne[a] = ne[a];
                    GGML_ASSERT(off + vne[a] <= full->ne[a]);
                    ggml_tensor * v = ggml_view_4d(simple_ctx, full, vne[0], vne[1], vne[2], vne[3],
                            full->nb[1], full->nb[2], full->nb[3], size_t(off) * full->nb[a]);
                    if (v == nullptr) {
                        GGML_LOG_ERROR("%s: shadow container exhausted for a slice of '%s'\n", __func__, tensor->src[i]->name);
                        return GGML_STATUS_ALLOC_FAILED;
                    }
                    ggml_format_name(v, "%s (slice)", tensor->src[i]->name);
                    if (full->buffer != nullptr && full->data != nullptr) {
                        ggml_backend_view_init(v);
                    }
                    t_ij->src[i] = v;
                }
            }
        }

        simple_tensors.push_back(t_ij);
    }

    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state.ne[j] == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (split_state_src.ne[j] == 0) {
                    simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
            }
            continue;
        }
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    stc.simple_tensors[tensor] = { std::move(simple_tensors), ggml_backend_meta_shadow_fp::of(tensor) };

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;

    // static tensors keep their shadows in place. Graph tensors get their shadows
    // when their graph's plan is built; here the allocation epoch moves so cached
    // plans re-check their fingerprints, and the split-state cache is refreshed in
    // allocation order - resolving it lazily at compute time can recurse through
    // the whole ancestor chain and overflow the stack.
    if (buf_ctx->stc_static.simple_tensors.find(tensor) != buf_ctx->stc_static.simple_tensors.end()) {
        return ggml_backend_meta_buffer_init_tensor_impl(buf_ctx->stc_static, tensor);
    }
    g_meta_alloc_epoch.fetch_add(1, std::memory_order_relaxed);
    ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ true);
    return GGML_STATUS_SUCCESS;
}

static void lp169_flush_sync_fwd();
static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    lp169_flush_sync_fwd(); // local patch 0169
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1], nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_memset(simple_tensor, value, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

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
struct dev_state {
    ggml_backend_dev_t   dev         = nullptr;
    ggml_backend_event_t ev          = nullptr;
    ggml_backend_t       rec_backend = nullptr;
    bool                 valid       = false;
    bool                 looked      = false; // 0169b
    scatter_fn_t         scatter     = nullptr;
    ggml_backend_buffer_t stage      = nullptr; // 0169c: device copy of the packed blob (one DMA, then the scatter reads VRAM)
    ggml_backend_event_t ring_ev[8]    = {};      // 0169f: per staging slot, recorded after that slot's uploads
    bool                 ring_valid[8] = {};
    int                  last_k        = -1;
};
static std::mutex             mtx;
static std::atomic<bool>      any{false};
static std::vector<entry>     pending;
static std::vector<uint8_t>   host;
static std::vector<dev_state> devs;
// 0169f: ring of pinned staging slots (and matching regions of each GPU's VRAM staging buffer). A flush waits only
// for the uploads of the slot it reuses, RING flushes ago; 0169e waited for the previous flush, which blocked the host
// behind queued graphs (TBS q38 32k +3.5 %).
static constexpr int          RING = 8;
static ggml_backend_buffer_t  ring_pin[RING] = {};
static size_t                 ring_cap = 0;
static int                    ring_i   = 0;

// 0 = off, 1 = async copy per input, 2 (default) = one scatter kernel per GPU (0169b, CUDA only; falls back to 1)
static int mode() {
    static const int m = [] { const char * v = getenv("GGML_META_LP169"); return v == nullptr ? 2 : atoi(v); }();
    return m;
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

static void flush_sync_locked() {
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
        for (dev_state & d : devs) {
            for (int k = 0; k < RING; k++) {
                if (d.ring_valid[k]) {
                    ggml_backend_event_synchronize(d.ring_ev[k]);
                }
            }
            if (d.stage != nullptr) {
                ggml_backend_buffer_free(d.stage);
                d.stage = nullptr;
            }
        }
        for (int k = 0; k < RING; k++) {
            if (ring_pin[k] != nullptr) {
                ggml_backend_buffer_free(ring_pin[k]);
                ring_pin[k] = nullptr;
            }
        }
        ring_cap = std::max<size_t>(2*need, 1u << 20);
    }
    const int slot = ring_i;
    ring_i = (ring_i + 1) % RING;
    for (dev_state & d : devs) {
        if (d.ring_valid[slot]) {
            ggml_backend_event_synchronize(d.ring_ev[slot]); // RING flushes ago: normally long done
        }
    }
    if (ring_pin[slot] == nullptr) {
        ggml_backend_buffer_type_t hbt = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends[0]));
        if (hbt != nullptr) {
            ring_pin[slot] = ggml_backend_buft_alloc_buffer(hbt, ring_cap);
        }
    }
    ggml_backend_buffer_t pinned = ring_pin[slot];
    const uint8_t * src = host.data();
    if (pinned != nullptr) {
        memcpy(ggml_backend_buffer_get_base(pinned), host.data(), host.size());
        src = (const uint8_t *) ggml_backend_buffer_get_base(pinned);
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
            if (blob > ring_cap) {
                continue;
            }
            if (d.stage == nullptr) {
                d.stage = ggml_backend_buft_alloc_buffer(bt, RING*ring_cap);
            }
            if (d.stage == nullptr) {
                continue;
            }
            char * dbase = (char *) ggml_backend_buffer_get_base(d.stage) + (size_t) slot*ring_cap;
            seg * tab = (seg *) ((char *) ggml_backend_buffer_get_base(pinned) + tab_off);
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
            ggml_backend_tensor_set_async(backends[j], &st, ggml_backend_buffer_get_base(pinned), 0, blob);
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

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && split_state.n_segments == 1 && split_state.nr[0] == 1 &&
            lp169::defer(buffer, tensor, n_bufs, data, offset, size)) { // local patch 0169
        return;
    }
    lp169::flush_sync_if_overlap(tensor, n_bufs); // local patch 0169/0169e: keep write order where ranges overlap

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            if (row_count == 1) {
                // local patch 0120: a single row (e.g. one recurrent-state cell split by heads): the repeats of a segment
                // are contiguous on each GPU, so one strided copy per GPU and segment (was one synchronous copy per repeat)
                for (size_t s = 0; s < split_state.n_segments; s++) {
                    size_t seg_bytes = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        seg_bytes += split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                    }
                    size_t off_j = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        if (nbytes > 0) {
                            ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data + off_j,
                                simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes, split_state.nr[s], nbytes, seg_bytes);
                        }
                        off_j             += nbytes;
                        simple_offsets[j] += split_state.nr[s]*nbytes;
                    }
                    offset_data += split_state.nr[s]*seg_bytes;
                }
                GGML_ASSERT(offset_data == size);
                return;
            }
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_set(simple_tensor, data, offset, size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    lp169::flush_sync(); // local patch 0169
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1];
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            if (row_count == 1) {
                // local patch 0120: a single row (e.g. one recurrent-state cell split by heads): the repeats of a segment
                // are contiguous on each GPU, so one strided copy per GPU and segment (was one synchronous copy per repeat)
                for (size_t s = 0; s < split_state.n_segments; s++) {
                    size_t seg_bytes = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        seg_bytes += split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                    }
                    size_t off_j = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        if (nbytes > 0) {
                            ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data + off_j,
                                simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes, split_state.nr[s], nbytes, seg_bytes);
                        }
                        off_j             += nbytes;
                        simple_offsets[j] += split_state.nr[s]*nbytes;
                    }
                    offset_data += split_state.nr[s]*seg_bytes;
                }
                GGML_ASSERT(offset_data == size);
                return;
            }
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0];
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1], nbytes,
                            row_count, simple_tensor->nb[1], tensor->nb[1]);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get(simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void lp169_flush_sync_fwd() { lp169::flush_sync(); }
static void lp169_drop_fwd(ggml_backend_buffer_t buffer) { lp169::drop(buffer); }

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    lp169::flush_sync(); // local patch 0169
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    lp169::flush_sync(); // local patch 0169
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    // one graph's shadows per world; graphs hold a few thousand nodes, so 64k
    // tensor slots per simple buffer leave a wide margin at ~24 MiB per container
    const ggml_init_params params = {
        /*.mem_size   =*/ 64*1024*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        bufs.push_back(ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size));
        if (bufs.back() == nullptr) {
            // local patch 0187e: fail like a simple buffer type (callers such as ggml-alloc handle NULL), not abort
            GGML_LOG_ERROR("%s: allocating %.2f MiB on device %zu of %s failed\n", __func__, size / 1024.0 / 1024.0, i,
                ggml_backend_buft_name(buft));
            bufs.pop_back();
            for (ggml_backend_buffer_t b : bufs) {
                ggml_backend_buffer_free(b);
            }
            return nullptr;
        }
        max_size = std::max(max_size, ggml_backend_buffer_get_size(bufs.back()));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, params, (int) n_simple_bufts, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    // Maximum number of views per statically allocated tensor that can be created between evals (upstream #27173: 64,
    // recurrent-state rollback needs (n_rs_seq + 1) views per cache tensor per eval under tensor split).
    constexpr size_t compute_headroom = 64;
    constexpr size_t compute_headroom_min = 256; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static(params_static, n_simple_bufts);

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, params_compute, (int) n_simple_bufts, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        if (!meta_buf_ctx->bufs[i]) {
            // split ladder fix: out of memory on one device is an error the caller reports (the model loader and the
            // caches throw "unable to allocate"), not an abort. Name the device, the size and the largest tensors with
            // their placement, so a MIRRORED copy that does not fit is visible: LLAMA_SPLIT_FORCE can move it.
            size_t need = 0, need_mirr = 0;
            std::vector<std::pair<size_t, const ggml_tensor *>> big;
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                const size_t sz = ggml_backend_buft_get_alloc_size(simple_buft, t);
                need += sz;
                big.emplace_back(sz, t);
            }
            const size_t n_shown = std::min<size_t>(big.size(), 8);
            std::partial_sort(big.begin(), big.begin() + n_shown, big.end(),
                    [](const auto & a, const auto & b) { return a.first > b.first; });
            std::map<const ggml_tensor *, const ggml_tensor *> meta_of;   // simple tensor -> meta tensor
            for (int k = 0; k < n_tensors; k++) {
                meta_of[ggml_backend_meta_buffer_simple_tensor(tensors[k], i)] = tensors[k];
            }
            for (const auto & b : big) {
                const auto it = meta_of.find(b.second);
                if (it != meta_of.end() && ggml_backend_meta_get_split_state(meta_buf_ctx->stc_static, it->second,
                            /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    need_mirr += b.first;
                }
            }
            GGML_LOG_ERROR("%s: out of device memory: could not allocate %.2f MiB on %s (part %zu of a split buffer, "
                    "%.2f MiB of it MIRRORED on every device). Largest tensors on that device:\n",
                    __func__, need/1048576.0, ggml_backend_buft_name(simple_buft), i, need_mirr/1048576.0);
            for (size_t k = 0; k < n_shown; k++) {
                const auto it = meta_of.find(big[k].second);
                const char * where = it == meta_of.end() ? "?" : ggml_backend_meta_split_axis_name(
                        ggml_backend_meta_get_split_state(meta_buf_ctx->stc_static, it->second, /*assume_sync =*/ true).axis);
                GGML_LOG_ERROR("%s:   %-48s %9.2f MiB  [%s]\n", __func__, big[k].second->name, big[k].first/1048576.0, where);
            }
            for (int k = 0; k < n_tensors; k++) {
                tensors[k]->buffer = nullptr;
                tensors[k]->data   = nullptr;
            }
            ggml_backend_buffer_free(meta_buf);
            return nullptr;
        }
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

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
// for the peer, and the peer thread waits behind the module load's driver lock: deadlock (seen at warmup, Hub 12-07).
// With the barrier the peer half is always already enqueued, so every spin ends (the ordering argument of mode 0/2).
// GGML_META_LP170_SPIN_US: how long an idle worker spins before it sleeps (default 20000; a futex wake costs ~the gain).
namespace lp170 {
static int mode() {
    static const int m = [] { const char * v = getenv("GGML_META_LP170"); return v == nullptr ? 2 : atoi(v); }();
    return m;
}
// 0170e: only decode-sized graphs (launch-bound) use the launch threads: the first AllReduce tensor of the graph must
// have <= GGML_META_LP170_MAX_NE elements (default 65536: decode and draft verification of two slots). Prefill graphs
// are GPU-bound; there the spinning worker only took a CPU from the batch threads (TBS production pinning, Qwen3.6
// prefill -1.2 / -2.2 % at 4k / 16k).
static int64_t max_ne() {
    static const int64_t ne = [] { const char * v = getenv("GGML_META_LP170_MAX_NE"); return v == nullptr ? (int64_t) 65536 : (int64_t) atoll(v); }();
    return ne;
}
static int64_t spin_us() {
    static const int64_t us = [] { const char * v = getenv("GGML_META_LP170_SPIN_US"); return v == nullptr ? (int64_t) 20000 : (int64_t) atoll(v); }();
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
    static const bool on = [] { const char * v = getenv("GGML_META_LP170_YIELD"); return v == nullptr || atoi(v) != 0; }();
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
                    wk->cv.wait(lk, [&] { return wk->posted.load() != seen || stop.load(); });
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

struct ggml_backend_meta_context {
    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        ggml_backend_t backend;

        std::vector<cgraph_config>           cgraphs;
        std::vector<ggml_tensor *>           nodes;
        std::vector<ggml_backend_buffer_ptr> bufs;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    // one cached subgraph decomposition of a computed graph. Several live graphs can
    // alternate (e.g. draft and verification evals of speculative decoding); caching
    // per uid avoids re-deriving the decomposition on every alternation.
    struct graph_plan {
        uint64_t uid         = 0;
        const ggml_cgraph * gptr = nullptr; // local patch 0185: the caller's graph object (stable per scheduler slot)
        uint64_t alloc_epoch = 0; // g_meta_alloc_epoch at build/validation time
        uint64_t last_used   = 0;
        size_t   n_subgraphs = 0;

        ggml_context_ptr ctx; // storage for the per-backend subgraph cgraphs
        size_t ctx_size = 0;

        // node fingerprints prove on reuse that the user graph's recycled tensor
        // structs still describe the state the shadows were built from
        std::vector<ggml_backend_meta_shadow_fp> node_fps;
        std::vector<ggml_backend_buffer_t>       buffers; // meta buffers this graph touches

        struct per_backend {
            std::vector<cgraph_config> cgraphs;
            std::vector<ggml_tensor *> nodes;
        };
        std::vector<per_backend> pb;

        // local patch 0090: lanes; the state tensors (by view root) that each subgraph reads or writes
        std::vector<std::vector<const ggml_tensor *>> lane_touch;
    };
    static constexpr size_t N_PLANS = 16;

    std::string                 name;
    std::vector<backend_config> backend_configs;
    ggml_context_ptr            ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    int                         max_nnodes    = 0;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs = 0;

    graph_plan plans[N_PLANS];
    uint64_t   plan_tick = 0;

    void *                               comm_ctx       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;

    // local patch 0090: lanes, meta backends of one device that compute consecutive graphs on their own streams so
    // that the AllReduce of one graph overlaps with the compute of the other, see ggml_backend_meta_share_lanes()
    struct lane_group {
        ggml_backend_meta_context * ctx[2] = { nullptr, nullptr };
    };
    std::shared_ptr<lane_group>                    lanes;
    std::vector<std::vector<ggml_backend_event_t>> lane_events;     // [subgraph][simple backend], recorded once computed
    std::unordered_map<const ggml_tensor *, size_t> lane_last_touch; // state tensor -> last subgraph index that touched it

    std::unique_ptr<lp170_pool> lp170; // local patch 0170: launch threads for devices 1.., created on first use

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
        }
        name += ")";

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);
        }
    }

    ~ggml_backend_meta_context() {
        lp170.reset(); // local patch 0170: join the launch threads before anything they use goes away
        for (auto & events : lane_events) {   // local patch 0090
            for (ggml_backend_event_t event : events) {
                ggml_backend_event_free(event);
            }
        }
        if (lanes) {
            for (auto & c : lanes->ctx) {
                if (c == this) {
                    c = nullptr;
                }
            }
        }
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        for (auto & bc : backend_configs) {
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

// local patch 0169: upload the staged graph inputs on this meta backend's GPU streams
static void lp169_flush_backend(ggml_backend_t backend) {
    if (!lp169::enabled()) {
        return;
    }
    const size_t n = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(n <= 16);
    ggml_backend_t bk[16];
    for (size_t j = 0; j < n; j++) {
        bk[j] = ggml_backend_meta_simple_backend(backend, j);
    }
    lp169::flush_async(bk, n);
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    lp169_flush_backend(backend); // local patch 0169
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_tensor_set_async(
                        ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    lp169_flush_backend(backend); // local patch 0169
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1];
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1];
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            // TODO other simple backend may be better
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, 0);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, 0);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    // local patch 0169d: no flush here. ggml_backend_sched synchronizes before every user-input copy, so a flush here
    // split the staged inputs into one upload per input (nsys: 43 scatter kernels per token). Staged data is already
    // owned by the host staging; every reader (graph_compute, get_tensor, async get/set) flushes first.
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

static enum ggml_status ggml_backend_meta_graph_compute_impl(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    lp169_flush_backend(backend); // local patch 0169: staged graph inputs, async on the compute streams

    // Look up a cached subgraph decomposition for this graph. Several live graphs can
    // alternate under speculative decoding; a per-uid plan cache avoids re-deriving
    // the decomposition and keeps the simple backends' own graph caches warm.
    ggml_backend_meta_context::graph_plan * plan = nullptr;
    if (cgraph->uid != 0) {
        for (auto & p : backend_ctx->plans) {
            if (p.uid == cgraph->uid) {
                plan = &p;
                break;
            }
        }
    }

    static const int meta_dbg = [] {
        const char * env = getenv("GGML_META_DEBUG");
        return env != nullptr ? atoi(env) : 0;
    }();
    // local patch 0185: a uid miss from the same caller graph object (a scheduler slot rebuilt its graph) rebuilds
    // into that graph's previous plan and shadow containers: stable shadow addresses keep the simple backends' graph
    // caches (CUDA graph keys) warm, so only the subgraphs whose shapes changed get updated. GGML_META_PLAN_BY_GRAPH=0
    // restores LRU eviction.
    static const bool plan_by_graph = [] { const char * e = getenv("GGML_META_PLAN_BY_GRAPH"); return e == nullptr || atoi(e) != 0; }();
    ggml_backend_meta_context::graph_plan * plan_reuse = nullptr;
    if (plan == nullptr && plan_by_graph && cgraph->uid != 0) {
        for (auto & p : backend_ctx->plans) {
            if (p.uid != 0 && p.gptr == cgraph) {
                // 0185b: p.buffers can hold buffers freed since (a rebuild reallocates compute buffers): only touch the
                // buffers this graph uses now, matched by pointer, never dereference the plan's stale entries
                std::vector<ggml_backend_buffer_t> cur;
                auto add_cur = [&](ggml_backend_buffer_t buf) {
                    if (buf != nullptr && ggml_backend_buffer_is_meta(buf) && std::find(cur.begin(), cur.end(), buf) == cur.end()) {
                        cur.push_back(buf);
                    }
                };
                for (int i = 0; i < cgraph->n_leafs; i++) {
                    add_cur(cgraph->leafs[i]->buffer);
                }
                for (int i = 0; i < cgraph->n_nodes; i++) {
                    add_cur(cgraph->nodes[i]->buffer);
                }
                for (ggml_backend_buffer_t buf : cur) {
                    if (std::find(p.buffers.begin(), p.buffers.end(), buf) != p.buffers.end()) {
                        ((ggml_backend_meta_buffer_context *) buf->context)->relabel_graph_stc(p.uid, cgraph->uid);
                    }
                }
                p.uid = 0;
                plan_reuse = &p;
                break;
            }
        }
    }

    if (meta_dbg > 0) {
        GGML_LOG_DEBUG("meta: compute uid=%llu n_nodes=%d plan=%s\n",
                (unsigned long long) cgraph->uid, cgraph->n_nodes,
                plan == nullptr ? (plan_reuse ? "MISS-same-graph" : "MISS") : "hit");
    }

    if (plan != nullptr) {
        // bind this graph's shadow containers; an evicted container or a node
        // whose recycled struct changed state invalidates the whole plan
        bool ok = true;
        for (ggml_backend_buffer_t buf : plan->buffers) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
            ggml_backend_meta_simple_tensor_container * stc = buf_ctx->find_graph_stc(cgraph->uid);
            if (stc == nullptr) {
                ok = false;
                break;
            }
            buf_ctx->stc_active = stc;
        }
        if (ok && plan->alloc_epoch != g_meta_alloc_epoch.load(std::memory_order_relaxed)) {
            ok = plan->node_fps.size() == (size_t) cgraph->n_nodes;
            for (int i = 0; i < cgraph->n_nodes && ok; i++) {
                ok = plan->node_fps[i] == ggml_backend_meta_shadow_fp::of(cgraph->nodes[i]);
            }
            if (ok) {
                plan->alloc_epoch = g_meta_alloc_epoch.load(std::memory_order_relaxed);
            }
        }
        if (!ok) {
            plan->uid = 0; // rebuild into this slot below
            plan = nullptr;
        }
    }

    const bool needs_rebuild = plan == nullptr;

    bool max_nnodes_raised = false;
    if (cgraph->n_nodes > backend_ctx->max_nnodes) {
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.nodes.resize(cgraph->n_nodes);
            bcj.cgraphs.resize(cgraph->n_nodes);
        }
        backend_ctx->max_nnodes = cgraph->n_nodes;
        max_nnodes_raised = true;
        assert(needs_rebuild);
    }

    std::vector<ggml_backend_buffer_t> used_buffers;
    if (needs_rebuild) {
        // every graph gets fresh shadow containers: shadows reference each other,
        // so partial reuse across graph generations dangles source pointers
        {
            auto add_buf = [&](ggml_backend_buffer_t buf) {
                if (buf == nullptr || !ggml_backend_buffer_is_meta(buf)) {
                    return;
                }
                if (std::find(used_buffers.begin(), used_buffers.end(), buf) == used_buffers.end()) {
                    used_buffers.push_back(buf);
                }
            };
            for (int i = 0; i < cgraph->n_leafs; i++) {
                add_buf(cgraph->leafs[i]->buffer);
            }
            for (int i = 0; i < cgraph->n_nodes; i++) {
                add_buf(cgraph->nodes[i]->buffer);
            }
            for (ggml_backend_buffer_t buf : used_buffers) {
                ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
                buf_ctx->stc_active = buf_ctx->create_graph_stc(cgraph->uid);
            }
        }
        size_t n_subgraphs  = 0;
        size_t max_tmp_size = 0;

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (!ggml_backend_buffer_is_meta(node->buffer)) {
                    // [TAG_META_HOST_VIEWS]
                    GGML_ASSERT(ggml_backend_meta_is_host_view(node));

                    // keep the node as is, mapping it to a simple tensor is not possible
                    bcj.nodes[i] = node;
                    continue;
                }
                bcj.nodes[i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                GGML_ASSERT(bcj.nodes[i]);
            }
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (next->op == GGML_OP_MUL && next->src[0] == node &&
                                ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = ggml_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE && ggml_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            int i_start = 0;
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                const bool final_node = i + 1 == cgraph->n_nodes;
                const bool host_view = node->view_src != nullptr && node->view_src->op == GGML_OP_NONE &&
                    ggml_backend_buffer_is_host(node->view_src->buffer);
                if (host_view && !final_node) {
                    continue;
                }
                // A trailing host view still ends the subgraph.
                const bool partial = !host_view &&
                    ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL;
                if (partial) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                if (!final_node && !partial) {
                    continue;
                }

                const int i_delayed = host_view || (node->flags & GGML_TENSOR_FLAG_BCAST) ? i : get_i_delayed(i);

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the nodes until that point also need to have their compute flag disabled.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if ((bcj.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                bcj.nodes[ii]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                            }
                        }
                    }
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                n_subgraphs++;
                i_start = i + 1;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        // aux graph/node pools for the fallback AllReduce; shared per-eval scratch
        if (max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs) {
            backend_ctx->max_subgraphs = std::max(backend_ctx->max_subgraphs, n_subgraphs);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_aux + mem_per_device_nodes_aux),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx.reset(ggml_init(params));
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = ggml_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        // evict the least recently used plan and build into it; the subgraph cgraphs are
        // owned by the plan so cached plans survive later rebuilds
        if (plan == nullptr && plan_reuse != nullptr) {
            plan = plan_reuse; // 0185
        }
        if (plan == nullptr) {
            plan = &backend_ctx->plans[0];
            for (auto & p : backend_ctx->plans) {
                if (p.uid == 0) {
                    plan = &p;
                    break;
                }
                if (p.last_used < plan->last_used) {
                    plan = &p;
                }
            }
        }
        plan->uid         = cgraph->uid;
        plan->gptr        = cgraph; // 0185
        plan->alloc_epoch = g_meta_alloc_epoch.load(std::memory_order_relaxed);
        plan->n_subgraphs = n_subgraphs;
        plan->buffers     = used_buffers;
        plan->node_fps.resize(cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            plan->node_fps[i] = ggml_backend_meta_shadow_fp::of(cgraph->nodes[i]);
        }
        {
            // recycle the evicted plan's storage when it is big enough; a fresh
            // multi-MB allocation per rebuild costs real time on this hot path
            const size_t mem_size = n_backends*n_subgraphs*ggml_graph_overhead_custom(cgraph->n_nodes, false) + ggml_graph_overhead();
            if (plan->ctx == nullptr || plan->ctx_size < mem_size) {
                const ggml_init_params params = {
                    /*.mem_size   =*/ mem_size,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                plan->ctx.reset(ggml_init(params));
                plan->ctx_size = mem_size;
            } else {
                ggml_reset(plan->ctx.get());
            }
        }
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i = 0; i < n_subgraphs; i++) {
                bcj.cgraphs[i].cgraph_main = ggml_new_graph_custom(plan->ctx.get(), cgraph->n_nodes, /*grads =*/ false);
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
                const size_t i_node_start = bcj.cgraphs[i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? bcj.cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = bcj.nodes[i_node];
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }

        // store the built decomposition in the plan
        plan->pb.assign(n_backends, {});
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            plan->pb[j].nodes.assign(bcj.nodes.begin(), bcj.nodes.begin() + cgraph->n_nodes);
            plan->pb[j].cgraphs.assign(bcj.cgraphs.begin(), bcj.cgraphs.begin() + n_subgraphs);
        }
    } else {
        // cached plan: restore the working arrays
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            std::copy(plan->pb[j].nodes.begin(),   plan->pb[j].nodes.end(),   bcj.nodes.begin());
            std::copy(plan->pb[j].cgraphs.begin(), plan->pb[j].cgraphs.end(), bcj.cgraphs.begin());
        }
    }

    plan->last_used = ++backend_ctx->plan_tick;

    const size_t n_subgraphs_exec = plan->n_subgraphs;

    // local patch 0090: lanes. A subgraph waits on each device for the subgraphs of the other lane that last read or
    // wrote the state tensors it reads or writes (KV cache, recurrent state), whichever graph and subgraph index that
    // was. The AllReduce after a subgraph is not waited for, it overlaps with the compute of the other lane. An event
    // that the other lane recorded again since is later in its stream, so waiting for it waits for at least as much.
    ggml_backend_meta_context * lane_other = nullptr;
    if (backend_ctx->lanes) {
        if (plan->lane_touch.size() != n_subgraphs_exec) {
            auto state_root = [](const ggml_tensor * t) -> const ggml_tensor * {
                while (t->view_src != nullptr) {
                    t = t->view_src;
                }
                if (t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
                    return nullptr;
                }
                const enum ggml_backend_buffer_usage usage = ggml_backend_buffer_get_usage(t->buffer);
                return usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS || usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE ? nullptr : t;
            };
            plan->lane_touch.assign(n_subgraphs_exec, {});
            const auto & cfg = backend_ctx->backend_configs[0].cgraphs;
            for (size_t i_graph = 0; i_graph < n_subgraphs_exec; i_graph++) {
                auto & touch = plan->lane_touch[i_graph];
                const int i_start_g = cfg[i_graph].offset;
                const int i_stop_g  = i_graph + 1 < n_subgraphs_exec ? cfg[i_graph + 1].offset : cgraph->n_nodes;
                for (int i_node = i_start_g; i_node < i_stop_g; i_node++) {
                    const ggml_tensor * node = cgraph->nodes[i_node];
                    if (const ggml_tensor * root = state_root(node)) {
                        touch.push_back(root);
                    }
                    for (int k = 0; k < GGML_MAX_SRC; k++) {
                        if (node->src[k] != nullptr) {
                            if (const ggml_tensor * root = state_root(node->src[k])) {
                                touch.push_back(root);
                            }
                        }
                    }
                }
                std::sort(touch.begin(), touch.end());
                touch.erase(std::unique(touch.begin(), touch.end()), touch.end());
            }
        }
        lane_other = backend_ctx->lanes->ctx[0] == backend_ctx ? backend_ctx->lanes->ctx[1] : backend_ctx->lanes->ctx[0];
        while (backend_ctx->lane_events.size() < n_subgraphs_exec) {
            std::vector<ggml_backend_event_t> events(n_backends);
            for (size_t j = 0; j < n_backends; j++) {
                events[j] = ggml_backend_event_new(ggml_backend_get_device(backend_ctx->backend_configs[j].backend));
                GGML_ASSERT(events[j] != nullptr);
            }
            backend_ctx->lane_events.push_back(std::move(events));
        }
    }
    std::vector<size_t> lane_waits;

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };


    // local patch 0170b: mode 3, one launch thread per device for the whole graph when every AllReduce is lp0029
    // 0170e: graph size class (the first AllReduce tensor; a graph without one is a single subgraph: no launch threads)
    bool lp170_small = false;
    if (n_backends > 1 && n_subgraphs_exec > 1) {
        ggml_cgraph * cg0 = backend_ctx->backend_configs[0].cgraphs[0].cgraph_main;
        lp170_small = ggml_nelements(cg0->nodes[cg0->n_nodes - 1]) <= lp170::max_ne();
    }
    if (lp170_small && lp170::mode() == 3 && n_backends == 2 && backend_ctx->comm_ctx != nullptr) {
        typedef bool (*rank_fn_t)(void *, ggml_tensor **, int, bool);
        static rank_fn_t rank_fn = (rank_fn_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_ctx->backend_configs[0].backend)), "ggml_backend_comm_lp170_rank");
        bool ok = rank_fn != nullptr;
        std::vector<std::array<ggml_tensor *, 2>> ar_nodes(n_subgraphs_exec);
        for (size_t i = 0; ok && i + 1 < n_subgraphs_exec; i++) {
            for (size_t j = 0; j < 2; j++) {
                ggml_cgraph * cg = backend_ctx->backend_configs[j].cgraphs[i].cgraph_main;
                ar_nodes[i][j] = cg->nodes[cg->n_nodes - 1];
            }
            ok = rank_fn(backend_ctx->comm_ctx, ar_nodes[i].data(), 0, true);
        }
        if (ok) {
            std::vector<std::vector<size_t>> waits_i(n_subgraphs_exec);
            if (lane_other != nullptr) {
                for (size_t i = 0; i < n_subgraphs_exec; i++) {
                    for (const ggml_tensor * t : plan->lane_touch[i]) {
                        auto it = lane_other->lane_last_touch.find(t);
                        if (it != lane_other->lane_last_touch.end()) {
                            waits_i[i].push_back(it->second);
                        }
                    }
                    std::sort(waits_i[i].begin(), waits_i[i].end());
                    waits_i[i].erase(std::unique(waits_i[i].begin(), waits_i[i].end()), waits_i[i].end());
                }
            }
            std::atomic<int>  bar_cnt{0};      // 0170c: arrivals, 2 per AllReduce
            std::atomic<bool> bar_abort{false};
            auto barrier = [&](size_t i) {
                bar_cnt.fetch_add(1);
                const int want = 2*(int) (i + 1);
                while (bar_cnt.load(std::memory_order_acquire) < want && !bar_abort.load(std::memory_order_relaxed)) {
                    lp170::cpu_relax();
                }
            };
            auto seq = [&, n_subgraphs_exec](size_t j) -> ggml_status {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < n_subgraphs_exec; i++) {
                    for (const size_t i_other : waits_i[i]) {
                        ggml_backend_event_wait(bcj.backend, lane_other->lane_events[i_other][j]);
                    }
                    const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
                    if (status != GGML_STATUS_SUCCESS) {
                        bar_abort.store(true); // NOTE: the peer's AllReduce half then waits forever, as with a failed NCCL call
                        return status;
                    }
                    if (backend_ctx->lanes) {
                        ggml_backend_event_record(backend_ctx->lane_events[i][j], bcj.backend);
                    }
                    if (i + 1 < n_subgraphs_exec) {
                        rank_fn(backend_ctx->comm_ctx, ar_nodes[i].data(), (int) j, false);
                        barrier(i); // 0170c
                    }
                }
                return GGML_STATUS_SUCCESS;
            };
            if (!backend_ctx->lp170) {
                backend_ctx->lp170.reset(new lp170_pool(n_backends - 1));
            }
            lp170_pool::worker * wk = backend_ctx->lp170->w[0].get();
            wk->fn = [&seq] { return seq(1); };
            backend_ctx->lp170->post(0);
            const ggml_status st0 = seq(0);
            const ggml_status st1 = backend_ctx->lp170->wait(0);
            if (backend_ctx->lanes) {
                for (size_t i = 0; i < n_subgraphs_exec; i++) {
                    for (const ggml_tensor * t : plan->lane_touch[i]) {
                        backend_ctx->lane_last_touch[t] = i;
                    }
                }
            }
            return st0 != GGML_STATUS_SUCCESS ? st0 : st1;
        }
    }

    for (size_t i = 0; i < n_subgraphs_exec; i++) {
        lane_waits.clear();   // local patch 0090
        if (lane_other != nullptr) {
            for (const ggml_tensor * t : plan->lane_touch[i]) {
                auto it = lane_other->lane_last_touch.find(t);
                if (it != lane_other->lane_last_touch.end()) {
                    lane_waits.push_back(it->second);
                }
            }
            std::sort(lane_waits.begin(), lane_waits.end());
            lane_waits.erase(std::unique(lane_waits.begin(), lane_waits.end()), lane_waits.end());
        }
        // local patch 0170: devices 1.. are launched by the pool's threads while this thread launches device 0
        const bool lp170_par = lp170_small && (lp170::mode() >= 2 || (lp170::mode() == 1 && i == 0));
        if (lp170_par) {
            if (!backend_ctx->lp170) {
                backend_ctx->lp170.reset(new lp170_pool(n_backends - 1));
            }
            for (size_t j = 1; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                lp170_pool::worker * wk = backend_ctx->lp170->w[j - 1].get();
                wk->backend = bcj.backend;
                wk->g       = bcj.cgraphs[i].cgraph_main;
                wk->waits.clear();
                for (const size_t i_other : lane_waits) {
                    wk->waits.push_back(lane_other->lane_events[i_other][j]);
                }
                wk->rec = backend_ctx->lanes ? backend_ctx->lane_events[i][j] : nullptr;
                backend_ctx->lp170->post(j - 1);
            }
        }
        for (size_t j = 0; j < (lp170_par ? 1 : n_backends); j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (const size_t i_other : lane_waits) {
                ggml_backend_event_wait(bcj.backend, lane_other->lane_events[i_other][j]);
            }
            const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, bcj.cgraphs[i].cgraph_main);
            if (status != GGML_STATUS_SUCCESS) {
                if (lp170_par) {
                    for (size_t k = 1; k < n_backends; k++) {
                        backend_ctx->lp170->wait(k - 1);
                    }
                }
                return status;
            }
            if (backend_ctx->lanes) {
                ggml_backend_event_record(backend_ctx->lane_events[i][j], bcj.backend);
            }
        }
        if (lp170_par) {
            ggml_status st_all = GGML_STATUS_SUCCESS;
            for (size_t k = 1; k < n_backends; k++) {
                const ggml_status st = backend_ctx->lp170->wait(k - 1);
                if (st != GGML_STATUS_SUCCESS) {
                    st_all = st;
                }
            }
            if (st_all != GGML_STATUS_SUCCESS) {
                return st_all;
            }
        }
        if (backend_ctx->lanes) {
            for (const ggml_tensor * t : plan->lane_touch[i]) {
                backend_ctx->lane_last_touch[t] = i;
            }
        }

        if (n_backends > 1 && i < n_subgraphs_exec - 1) {
            bool backend_allreduce_success = false;
            if (backend_ctx->comm_ctx) {
                std::vector<ggml_tensor *> nodes;
                nodes.reserve(n_backends);
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                    nodes.push_back(cgraph_ij->nodes[cgraph_ij->n_nodes-1]);
                }
                backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data());
            }

            if (!backend_allreduce_success) {
                const ggml_status status = allreduce_fallback(i);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

// local patch 0190: GGML_CUDA_LAUNCH_COUNT=1 logs the kernels each meta graph compute enqueued on each device (the kernel
// nodes of the CUDA graph chunks launched, see ggml-cuda.cu lp0190), averaged over GGML_CUDA_LAUNCH_COUNT_EVERY computes
// of the same node count (default 1000), so the decode graph (one compute per token) shows separately from the others.
// The simple backends are assumed to be CUDA devices 0..n-1 in order. AllReduce kernels are not included.
static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    static const bool lc_on = [] { const char * e = getenv("GGML_CUDA_LAUNCH_COUNT"); return e != nullptr && atoi(e) != 0; }();
    if (!lc_on) {
        return ggml_backend_meta_graph_compute_impl(backend, cgraph);
    }
    typedef uint64_t (*lc_fn_t)(int, int);
    // ggml-base cannot link against the higher-level global backend registry.
    // Resolve the optional hook from this graph's own backend (also works with plugins).
    ggml_backend_reg_t reg = nullptr;
    if (ggml_backend_meta_n_backends(backend) > 0) {
        ggml_backend_t first = ggml_backend_meta_simple_backend(backend, 0);
        reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(first));
    }
    const lc_fn_t lc_fn = reg ? (lc_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_lp_launch_count") : nullptr;
    static const int64_t every = [] { const char * e = getenv("GGML_CUDA_LAUNCH_COUNT_EVERY"); const long long v = e ? atoll(e) : 0; return (int64_t) (v > 0 ? v : 1000); }();
    const int n = (int) std::min<size_t>(ggml_backend_meta_n_backends(backend), 16);
    uint64_t k0[16] = {}, l0[16] = {}, d0[16] = {};
    if (lc_fn) {
        for (int j = 0; j < n; j++) {
            k0[j] = lc_fn(j, 0); // kernels
            l0[j] = lc_fn(j, 2); // CUDA graph launches
            d0[j] = lc_fn(j, 4); // computes without CUDA graphs (not counted)
        }
    }
    const ggml_status st = ggml_backend_meta_graph_compute_impl(backend, cgraph);
    if (!lc_fn) {
        return st;
    }
    struct acc { uint64_t computes = 0; uint64_t k[16] = {}; uint64_t l[16] = {}; uint64_t d[16] = {}; };
    static std::mutex mtx;
    static std::map<int, acc> by_nodes;
    std::lock_guard<std::mutex> lock(mtx);
    acc & a = by_nodes[cgraph->n_nodes];
    a.computes++;
    for (int j = 0; j < n; j++) {
        a.k[j] += lc_fn(j, 0) - k0[j];
        a.l[j] += lc_fn(j, 2) - l0[j];
        a.d[j] += lc_fn(j, 4) - d0[j];
    }
    if ((int64_t) a.computes >= every) {
        std::string line;
        char buf[160];
        for (int j = 0; j < n; j++) {
            snprintf(buf, sizeof(buf), " | dev%d: %.2f kernels, %.2f graph launches, %.3f direct subgraphs", j,
                    (double) a.k[j] / a.computes, (double) a.l[j] / a.computes, (double) a.d[j] / a.computes);
            line += buf;
        }
        GGML_LOG_INFO("lp0190 launch count: meta graph n_nodes=%d, per compute over %llu computes%s\n",
                cgraph->n_nodes, (unsigned long long) a.computes, line.c_str());
        a = acc();
    }
    return st;
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ nullptr,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

// local patch 0165: ask the backend's own comm context to reduce in exact FP32 (false = the backend's default heuristics)
bool ggml_backend_meta_set_exact_allreduce(ggml_backend_t meta_backend, bool exact) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    if (backend_ctx->comm_ctx == nullptr || backend_ctx->backend_configs.empty()) {
        return false;
    }
    using set_exact_t = void (*)(void *, bool);
    set_exact_t f = (set_exact_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
        ggml_backend_get_device(backend_ctx->backend_configs[0].backend)), "ggml_backend_comm_set_exact");
    if (f == nullptr) {
        return false;
    }
    f(backend_ctx->comm_ctx, exact);
    return true;
}

// local patch 0066
struct ggml_tensor * ggml_backend_meta_tensor_part(const struct ggml_tensor * tensor, size_t index) {
    return ggml_backend_meta_buffer_simple_tensor(tensor, index);
}
struct ggml_backend_meta_split_state ggml_backend_meta_tensor_split_state(const struct ggml_tensor * tensor) {
    return ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
}

bool ggml_backend_meta_share_lanes(ggml_backend_t meta_backend_a, ggml_backend_t meta_backend_b) {   // local patch 0090
    GGML_ASSERT(ggml_backend_is_meta(meta_backend_a) && ggml_backend_is_meta(meta_backend_b));
    GGML_ASSERT(meta_backend_a->device == meta_backend_b->device);
    auto * ctx_a = (ggml_backend_meta_context *) meta_backend_a->context;
    auto * ctx_b = (ggml_backend_meta_context *) meta_backend_b->context;
    GGML_ASSERT(!ctx_a->lanes && !ctx_b->lanes);
    for (const auto & bc : ctx_a->backend_configs) {   // the lanes are ordered with events on each device
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(bc.backend), &props);
        if (!props.caps.events) {
            return false;
        }
    }
    ctx_a->lanes = std::make_shared<ggml_backend_meta_context::lane_group>();
    ctx_b->lanes = ctx_a->lanes;
    ctx_a->lanes->ctx[0] = ctx_a;
    ctx_a->lanes->ctx[1] = ctx_b;
    return true;
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}

void ggml_backend_meta_probe_begin(void) {
    std::lock_guard<std::mutex> lock(g_meta_probe_mtx);
    g_meta_probe_hits.clear();
    g_meta_probe_on.store(true, std::memory_order_relaxed);
}

size_t ggml_backend_meta_probe_end(void) {
    std::lock_guard<std::mutex> lock(g_meta_probe_mtx);
    g_meta_probe_on.store(false, std::memory_order_relaxed);
    g_meta_probe_result.assign(g_meta_probe_hits.begin(), g_meta_probe_hits.end());
    g_meta_probe_hits.clear();
    g_meta_probe_epoch.fetch_add(1, std::memory_order_relaxed);
    g_meta_alloc_epoch.fetch_add(1, std::memory_order_relaxed);   // cached plans re-check their nodes
    return g_meta_probe_result.size();
}

const char * ggml_backend_meta_probe_name(size_t i) {
    std::lock_guard<std::mutex> lock(g_meta_probe_mtx);
    return i < g_meta_probe_result.size() ? g_meta_probe_result[i].c_str() : nullptr;
}
