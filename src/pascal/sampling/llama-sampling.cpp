// Device sampling on the llama side (local patches 0045, 0058, 0066, 0135, 0140, 0164), Alex_C.T Pascal fork,
// D5 category "sampling". Moved verbatim from src/llama-context.cpp; see docs/backend/pascal/sampling.md.
#include "ggml-pascal-modes.h"
#include <set>
#include "llama-context.h"
#include "pascal/fit/llama-decode-reserve.h" // local patch 0187f
#include "ggml.h"
#include "ggml-alloc.h" // local patch 0066
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "pascal/sampling/llama-lp140.h" // local patch 0140
#include "pascal/ubatch/llama-ubatch.h" // D5: adaptive ubatch (0175) lives in src/pascal/ubatch/
#include "llama.h"
#include <algorithm>
#include <atomic> // local patch 0066
#include <thread> // local patch 0124
#include <unordered_set>
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include "pascal/sampling/llama-sampling.h"

// local patch 0045: logits extraction that also handles a reduced-vocabulary MTP draft head (K < n_vocab rows): the K
// values are scattered into the full row, every other token gets -inf (the same mask a grammar applies).
// local patch 0058: logits rows known to hold the 0045 draft pattern (-inf outside the draft ids)
static thread_local std::unordered_set<const float *> lp58_pattern_rows;
static thread_local const int32_t * lp58_ids = nullptr;

void lp58_forget_all() {
    lp58_pattern_rows.clear();
}

void lp45_get_logits(ggml_backend_t be, ggml_tensor * t, float * dst, int64_t n_out, int64_t n_vocab,
        const std::vector<int32_t> & ids) {
    if (t->ne[0] == n_vocab) {
        if (!lp58_pattern_rows.empty()) {
            for (int64_t o = 0; o < n_out; ++o) {
                lp58_pattern_rows.erase(dst + o*n_vocab); // full logits land here: no longer the draft pattern
            }
        }
        ggml_backend_tensor_get_async(be, t, dst, 0, n_out*n_vocab*sizeof(float));
        return;
    }
    if (lp58_ids != ids.data()) {
        lp58_pattern_rows.clear();
        lp58_ids = ids.data();
    }
    const int64_t K = t->ne[0];
    GGML_ASSERT(K == (int64_t) ids.size());
    static thread_local std::vector<float> tmp;
    tmp.resize(n_out*K);
    ggml_backend_tensor_get_async(be, t, tmp.data(), 0, n_out*K*sizeof(float));
    ggml_backend_synchronize(be);
    for (int64_t o = 0; o < n_out; ++o) {
        float * row = dst + o*n_vocab;
        if (lp58_pattern_rows.insert(row).second) {
            std::fill(row, row + n_vocab, -INFINITY); // first use of this row: lay down the pattern once
        }
        const float * src = tmp.data() + o*K;
        for (int64_t k = 0; k < K; ++k) {
            row[ids[k]] = src[k];
        }
    }
}



// ---- local patch 0066 ---------------------------------------------------------------------------------------------
// (meta-backend declarations: llama-sampling.h)

// local patch 0135: one logits row of t as a full-vocab row (a reduced draft head scatters through ids, -inf elsewhere)
static void lp135_get_row(ggml_tensor * t, int64_t phys, int64_t n_vocab, const std::vector<int32_t> & ids, float * out) {
    if (t->ne[0] == n_vocab) {
        ggml_backend_tensor_get(t, out, (size_t) phys*t->nb[1], (size_t) n_vocab*sizeof(float));
        return;
    }
    const int64_t K = t->ne[0];
    GGML_ASSERT(K == (int64_t) ids.size());
    std::vector<float> tmp(K);
    ggml_backend_tensor_get(t, tmp.data(), (size_t) phys*t->nb[1], (size_t) K*sizeof(float));
    std::fill(out, out + n_vocab, -INFINITY);
    for (int64_t k = 0; k < K; ++k) {
        out[ids[k]] = tmp[k];
    }
}

bool lp135_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP135"); return PASCAL_ON("0135", !(e && atoi(e) == 0)); }();
    return on;
}

bool lp66_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP66"); return PASCAL_ON("0066", !(e && atoi(e) == 0)); }();
    return on && ggml_pascal_mode_on(ggml_pascal_sampling_selection_mode());
}

static constexpr int LP66_K = 64;

// local patch 0164: device sampling (0066/0140) on one non-meta CUDA backend (separate drafts, -sm none / layer)
bool lp164_single_ok(ggml_backend_t be) {
    static const bool on = [] { const char * e = getenv("LLAMA_LP164"); return PASCAL_ON("0164", !(e && atoi(e) == 0)); }();
    if (!on || be == nullptr || ggml_backend_is_meta(be)) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const bool ok = reg != nullptr && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
    if (ok) {
        PASCAL_FIRED("0164");
    }
    return ok;
}

bool llama_context::lp66_compute(ggml_backend_t be, ggml_tensor * t, int64_t n_out) {
    if (!be || t->type != GGML_TYPE_F32 || t->ne[2] != 1 || t->ne[3] != 1) {
        return false;
    }
    auto lp140_lazy = [&]() {   // local patch 0140: the lists stay in lp140's device buffers; host merge on demand (lp66_fetch)
        lp66.ids.assign(n_out, {}); lp66.vals.assign(n_out, {}); lp66.dev_min.assign(n_out, {});
        lp66.phys.resize(n_out);
        for (int64_t r = 0; r < n_out; r++) { lp66.phys[r] = r; }
        lp66.full.assign(n_out, 0);
        lp66.be = be; lp66.t = t; lp66.n_out = n_out; lp66.pending = true; lp66.lazy = true;
    };
    if (!ggml_backend_is_meta(be)) {   // local patch 0164: one GPU holds the whole row
        if (!lp164_single_ok(be) || !lp140_lists(be, t, n_out, 0, n_out)) {
            return false;
        }
        lp140_lazy();
        return true;
    }
    const ggml_backend_meta_split_state ss = ggml_backend_meta_tensor_split_state(t);
    const size_t n_dev = ggml_backend_meta_n_backends(be);
    if (ss.axis != GGML_BACKEND_SPLIT_AXIS_0 || ss.n_segments != 1 || ss.nr[0] != 1 || n_dev < 1 || n_dev > GGML_BACKEND_META_MAX_DEVICES) {
        return false;
    }
    // local patch 0140: the lists stay in lp140's device buffers; the host merge waits until the host sampler asks (lp66_fetch)
    if (n_dev == 2 && lp140_lists(be, t, n_out, 0, n_out)) {
        lp140_lazy();
        return true;
    }
    lp66.lazy = false;
    if (lp66.galloc.size() != n_dev) {
        for (auto g : lp66.galloc) { ggml_gallocr_free(g); }
        lp66.galloc.assign(n_dev, nullptr);
    }
    struct dev_out { std::vector<int32_t> idx; std::vector<float> val; int64_t off = 0; int k = 0; ggml_context * ctx = nullptr;
                     ggml_tensor * ti = nullptr; ggml_tensor * tv = nullptr; ggml_backend_t b = nullptr; };
    std::vector<dev_out> d(n_dev);
    int64_t off = 0;
    for (size_t j = 0; j < n_dev; j++) {
        ggml_tensor * part = ggml_backend_meta_tensor_part(t, j);
        const int64_t nv = ss.ne[j];
        d[j].off = off; off += nv;
        if (!part || part->ne[0] != nv || part->ne[1] < n_out || !ggml_is_contiguous(part)) {
            for (auto & x : d) { if (x.ctx) { ggml_free(x.ctx); } }
            return false;
        }
        d[j].k = (int) std::min<int64_t>(LP66_K, nv);
        d[j].b = ggml_backend_meta_simple_backend(be, j);
        ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
        d[j].ctx = ggml_init(ip);
        // a leaf on the part's memory: the part is a node of the model graph, and building from it would walk the whole graph
        if (part->nb[1] != (size_t) nv*sizeof(float) || part->data == nullptr) {
            for (auto & x : d) { if (x.ctx) { ggml_free(x.ctx); } }
            return false;
        }
        ggml_tensor * a = ggml_new_tensor_2d(d[j].ctx, GGML_TYPE_F32, nv, n_out);
        a->data = part->data; a->buffer = part->buffer;
        d[j].ti = ggml_top_k(d[j].ctx, a, d[j].k);
        d[j].tv = ggml_get_rows(d[j].ctx, ggml_reshape_3d(d[j].ctx, a, 1, nv, n_out), d[j].ti);
        ggml_cgraph * gf = ggml_new_graph_custom(d[j].ctx, 16, false);
        ggml_build_forward_expand(gf, d[j].tv);
        if (!lp66.galloc[j]) {
            lp66.galloc[j] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(d[j].b));
        }
        if (!ggml_gallocr_alloc_graph(lp66.galloc[j], gf) || ggml_backend_graph_compute_async(d[j].b, gf) != GGML_STATUS_SUCCESS) {
            for (auto & x : d) { if (x.ctx) { ggml_free(x.ctx); } }
            return false;
        }
    }
    GGML_ASSERT(off == t->ne[0]);
    for (size_t j = 0; j < n_dev; j++) {
        d[j].idx.resize((size_t) d[j].k * n_out);
        d[j].val.resize((size_t) d[j].k * n_out);
        ggml_backend_tensor_get_async(d[j].b, d[j].ti, d[j].idx.data(), 0, d[j].idx.size()*sizeof(int32_t));
        ggml_backend_tensor_get_async(d[j].b, d[j].tv, d[j].val.data(), 0, d[j].val.size()*sizeof(float));
    }
    for (size_t j = 0; j < n_dev; j++) {
        ggml_backend_synchronize(d[j].b);
        ggml_free(d[j].ctx);
    }
    lp66.ids.assign(n_out, {}); lp66.vals.assign(n_out, {}); lp66.dev_min.assign(n_out, {});
    const bool lp135 = t->ne[0] != (int64_t) model.vocab.n_tokens(); // local patch 0135: reduced draft head -> map the ids
    const std::vector<int32_t> & lp135_ids = model.mtp_draft_ids;
    std::vector<std::pair<float, int32_t>> m;
    for (int64_t r = 0; r < n_out; r++) {
        m.clear();
        lp66.dev_min[r].assign(n_dev, INFINITY);
        for (size_t j = 0; j < n_dev; j++) {
            float mn = INFINITY;
            for (int q = 0; q < d[j].k; q++) {
                const float v = d[j].val[(size_t) r*d[j].k + q];
                const int32_t id = (int32_t) (d[j].idx[(size_t) r*d[j].k + q] + d[j].off);
                m.emplace_back(v, lp135 ? lp135_ids[id] : id);
                mn = std::min(mn, v);
            }
            if (d[j].k < ss.ne[j]) {
                lp66.dev_min[r][j] = mn;   // this card's list is truncated: tokens below it may be missing
            }
        }
        std::sort(m.begin(), m.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
        lp66.ids[r].resize(m.size()); lp66.vals[r].resize(m.size());
        for (size_t q = 0; q < m.size(); q++) { lp66.vals[r][q] = m[q].first; lp66.ids[r][q] = m[q].second; }
    }
    lp66.phys.resize(n_out);
    for (int64_t r = 0; r < n_out; r++) { lp66.phys[r] = r; }
    lp66.full.assign(n_out, 0);
    lp66.be = be; lp66.t = t; lp66.n_out = n_out; lp66.pending = true;
    return true;
}

// local patch 0141: 0066 defers the full logits rows of a decode whose outputs are all in its first ubatch. When more ubatches
// follow (another sequence's prompt in the same batch), they reuse the compute buffer that holds lp66.t, and a later host read
// (n_probs, grammar resample, any sampler 0066 does not cover) got overwritten rows: both vocabulary halves alike, garbage tokens.
// Copy the rows to the host before the next ubatch runs.
void llama_context::lp66_flush() {
    if (!lp66.pending || !PASCAL_ON("0141", true)) {
        return;
    }
    PASCAL_FIRED("0141");
    ggml_backend_synchronize(lp66.be);
    const bool touched = lp140.materialized; // local patch 0140: a flush (0141) is not a host read
    lp66_materialize();
    lp140.materialized = touched;
}

void llama_context::lp66_materialize() {
    if (!lp66.pending) {
        return;
    }
    lp66.pending = false;
    lp140.materialized = true; // local patch 0140
    const int64_t n_vocab = model.vocab.n_tokens();
    for (int64_t r = 0; r < lp66.n_out; r++) {
        float * row = logits.data + r*n_vocab;
        lp135_get_row(lp66.t, lp66.phys[r], n_vocab, model.mtp_draft_ids, row); // local patch 0135
        if (lp66.t->ne[0] != n_vocab) {
            lp58_pattern_rows.insert(row);  // the row now holds the -inf pattern + the draft ids
        } else {
            lp58_pattern_rows.erase(row);
        }
        lp66.full[r] = 1;
        lp140_apply_bans_host(r); // local patch 0140
    }
}

int32_t llama_context::lp66_topk_ith(int32_t i, int32_t k, const int32_t ** ids, const float ** vals) {
    output_reorder();
    if (!lp66.pending || k <= 0) {
        return -1;
    }
    lp66_fetch(); // local patch 0140
    int64_t r;
    try { r = output_resolve_row(i); } catch (...) { return -1; }
    if (r < 0 || r >= lp66.n_out || lp66.full[r] || (size_t) k > lp66.vals[r].size()) {
        return -1;
    }
    const float thr = lp66.vals[r][k - 1];
    for (float mn : lp66.dev_min[r]) {
        if (mn >= thr) {
            return -1;     // a truncated card list reaches the threshold: tokens >= thr could be missing
        }
    }
    lp66.out_ids.clear(); lp66.out_vals.clear();
    std::vector<std::pair<int32_t, float>> sel;
    for (size_t q = 0; q < lp66.vals[r].size() && lp66.vals[r][q] >= thr; q++) {
        sel.emplace_back(lp66.ids[r][q], lp66.vals[r][q]);
    }
    std::sort(sel.begin(), sel.end());     // id order, like the CPU prefilter
    for (const auto & s : sel) { lp66.out_ids.push_back(s.first); lp66.out_vals.push_back(s.second); }
    static const bool check = [] { const char * e = getenv("LLAMA_LP66_CHECK"); return e && atoi(e) != 0; }();
    if (check) {   // proof mode: rebuild the CPU prefilter list from the full row and compare
        const int64_t n_vocab = model.vocab.n_tokens();
        std::vector<float> row(n_vocab);
        lp135_get_row(lp66.t, lp66.phys[r], n_vocab, model.mtp_draft_ids, row.data()); // local patch 0135
        std::vector<float> s(row); std::nth_element(s.begin(), s.begin() + (k - 1), s.end(), std::greater<float>());
        const float thr_cpu = s[k - 1];
        std::vector<int32_t> want;
        for (int32_t id = 0; id < (int32_t) n_vocab; id++) { if (row[id] >= thr_cpu) { want.push_back(id); } }
        bool same = want.size() == lp66.out_ids.size() && thr_cpu == thr;
        for (size_t q = 0; same && q < want.size(); q++) { same = want[q] == lp66.out_ids[q] && row[want[q]] == lp66.out_vals[q]; }
        static std::atomic<uint64_t> n_ok{0}, n_bad{0};
        if (same) { n_ok++; } else { n_bad++; LLAMA_LOG_WARN("LP66 CHECK MISMATCH row %lld k %d: cpu %zu ids thr %g, gpu %zu ids thr %g\n",
                    (long long) r, k, want.size(), thr_cpu, lp66.out_ids.size(), thr); }
        if (((n_ok + n_bad) & 255) == 0) { LLAMA_LOG_WARN("LP66 CHECK %llu ok, %llu mismatches\n",
                    (unsigned long long) n_ok.load(), (unsigned long long) n_bad.load()); }
    }
    *ids = lp66.out_ids.data(); *vals = lp66.out_vals.data();
    return (int32_t) sel.size();
}


// ---- local patch 0140: sampling on the devices (tensor split), vLLM-parity placement -----------------------------------
static bool lp140_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP140"); return PASCAL_ON("0140", !(e && atoi(e) == 0)); }();
    return on && ggml_pascal_mode_on(ggml_pascal_sampling_device_mode());
}

static bool lp140_draft_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP140_DRAFT"); return !(e && atoi(e) == 0); }();
    return on;
}

static bool lp140_check_mode() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP140_CHECK"); return e && atoi(e) != 0; }();
    return on;
}

static constexpr int     LP140_K        = 64;     // list length per device (every decode)
static constexpr int     LP140_KB       = 512;    // list length per device for open chains (top-p / min-p without top-k)
static constexpr int     LP140_OUT_S    = 128;    // = LP140_SMALL_O in lp140.cu
static constexpr int     LP140_OUT_B    = 1024;   // = LP140_BIG_O
static constexpr int     LP140_EXT_S    = 128;    // extra tokens per row: small / big launch
static constexpr int     LP140_EXT_B    = 256;
static constexpr int64_t LP140_MAX_ROWS = 8192;   // more outputs (prompt logits, perplexity) are not sampling

template <typename F> static F lp140_fn(const char * name) {
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    return reg ? (F) ggml_backend_reg_get_proc_address(reg, name) : (F) nullptr;
}

// (re)allocate tensors of the given sizes on a backend in their own context/buffer
static bool lp140_alloc(ggml_context ** ctx, ggml_backend_buffer_t * buf, ggml_backend_t b,
                        std::initializer_list<std::pair<ggml_tensor **, std::pair<ggml_type, int64_t>>> ts) {
    if (*buf) { ggml_backend_buffer_free(*buf); *buf = nullptr; }
    if (*ctx) { ggml_free(*ctx); *ctx = nullptr; }
    ggml_init_params ip = { (ts.size() + 1)*ggml_tensor_overhead(), nullptr, true };
    *ctx = ggml_init(ip);
    for (const auto & t : ts) {
        *t.first = ggml_new_tensor_1d(*ctx, t.second.first, std::max<int64_t>(1, t.second.second));
    }
    *buf = ggml_backend_alloc_ctx_tensors(*ctx, b);
    if (*buf == nullptr) {
        ggml_free(*ctx); *ctx = nullptr;
        return false;
    }
    return true;
}

// top-k lists of rows [row_off, row_off + n_out) of part j (logits rows of nv floats at pdata) into lv/li at row_off
bool llama_context::lp140_topk_into(int j, ggml_backend_t b, void * pdata, ggml_backend_buffer_t pbuf, int64_t nv,
                                    int64_t n_out, int k, ggml_tensor * lv, ggml_tensor * li, int64_t row_off) {
    if (!lp140.galloc[j]) {
        lp140.galloc[j] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
    }
    ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
    ggml_context * gc = ggml_init(ip);
    lp140.pending.push_back(gc);
    // a leaf on the part's memory: the part is a node of the model graph, and building from it would walk the whole graph
    ggml_tensor * a = ggml_new_tensor_2d(gc, GGML_TYPE_F32, nv, n_out);
    a->data = pdata; a->buffer = pbuf;
    ggml_tensor * ti = ggml_top_k(gc, a, k);
    ggml_tensor * tv = ggml_get_rows(gc, ggml_reshape_3d(gc, a, 1, nv, n_out), ti);
    // the results land directly in lp140's buffers (the allocator leaves tensors with data alone)
    ti->data = (char *) li->data + (size_t) row_off*k*sizeof(int32_t); ti->buffer = li->buffer;
    tv->data = (char *) lv->data + (size_t) row_off*k*sizeof(float);   tv->buffer = lv->buffer;
    ggml_cgraph * gf = ggml_new_graph_custom(gc, 16, false);
    ggml_build_forward_expand(gf, tv);
    return ggml_gallocr_alloc_graph(lp140.galloc[j], gf) && ggml_backend_graph_compute_async(b, gf) == GGML_STATUS_SUCCESS;
}

// copy n elements of t1 (on device 1, from element e0) to t0 (on device 0, same element offset); waits for device 1's stream
void llama_context::lp140_copy10(ggml_backend_t b1, ggml_backend_t b0, ggml_tensor * t1, ggml_tensor * t0, int64_t e0, int64_t n) {
    ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
    ggml_context * vc = ggml_init(ip);
    lp140.pending.push_back(vc);
    const size_t es = ggml_type_size(t1->type);
    ggml_tensor * s = ggml_view_1d(vc, t1, n, (size_t) e0*es); s->buffer = t1->buffer;
    ggml_tensor * d = ggml_view_1d(vc, t0, n, (size_t) e0*es); d->buffer = t0->buffer;
    ggml_backend_tensor_copy_async(b1, b0, s, d);
}

// the per-device top-K lists and row statistics of rows [row_off, row_off + n_out) of the logits of one ubatch, written into
// lp140's own buffers (device 1's rows are also copied to device 0). Nothing goes to the host. Called once per ubatch with
// outputs (single-ubatch decodes from lp66_compute, multi-ubatch decodes from the extraction loop); valid once every output
// row has been written.
bool llama_context::lp140_lists(ggml_backend_t be, ggml_tensor * t, int64_t n_out, int64_t row_off, int64_t n_total) {
    if (row_off == 0) {
        lp140.building = true;
        lp140.valid = false;
        lp140.parts_valid = false;
        for (auto * gc : lp140.pending) { ggml_free(gc); }
        lp140.pending.clear();
    }
    auto bail = [&](int line) {
        const bool dbg = llama_lp140_debug();
        static std::set<int> seen;   // lp149_dbg
        if (dbg && seen.insert(line).second) {
            const ggml_backend_meta_split_state ss = (be && ggml_backend_is_meta(be)) ? ggml_backend_meta_tensor_split_state(t)
                                                                                      : ggml_backend_meta_split_state{};
            LLAMA_LOG_WARN("lp140 debug: lists bail at llama-context.cpp:%d (t %s ne %lld,%lld,%lld type %d, meta %d, axis %d, "
                           "segments %d, nr0 %d, n_out %lld, n_total %lld)\n", line, t->name, (long long) t->ne[0],
                           (long long) t->ne[1], (long long) t->ne[2], (int) t->type, be ? (int) ggml_backend_is_meta(be) : -1,
                           (int) ss.axis, (int) ss.n_segments, (int) ss.nr[0], (long long) n_out, (long long) n_total);
            if (be && ggml_backend_is_meta(be)) {   // lp149_chain
                const ggml_tensor * c = t;
                for (int d = 0; c && d < 10; ++d, c = c->src[0]) {
                    const ggml_backend_meta_split_state cs = ggml_backend_meta_tensor_split_state(c);
                    LLAMA_LOG_WARN("lp140 debug:   [%d] %-10s %-24s ne %lld,%lld nb1 %zu axis %d seg %d ne_dev %lld/%lld\n", d, ggml_op_name(c->op),
                                   c->name, (long long) c->ne[0], (long long) c->ne[1], c->nb[1], (int) cs.axis, (int) cs.n_segments,
                                   (long long) cs.ne[0], (long long) cs.ne[1]);
                }
            }
        }
        lp140.building = false; lp140.valid = false; lp140.parts_valid = false; return false; };
    // full vocabulary, or a reduced draft head (local patch 0135: list ids are draft rows, mapped to token ids on the device)
    const bool reduced = t->ne[0] != (int64_t) model.vocab.n_tokens();
    if (!lp140.building || !lp140_enabled() || (reduced && !lp140_draft_enabled()) || be == nullptr ||
            (!ggml_backend_is_meta(be) && !lp164_single_ok(be)) ||   // local patch 0164
           
            t->type != GGML_TYPE_F32 || (reduced && (!lp135_enabled() || t->ne[0] != (int64_t) model.mtp_draft_ids.size())) ||
            t->ne[2] != 1 || t->ne[3] != 1 || n_total > LP140_MAX_ROWS || n_out < 1 || row_off + n_out > n_total) {
        return bail(__LINE__);
    }
    if (reduced) {
        PASCAL_FIRED("0135");
    }
    if (row_off == 0) {
        lp140.reduced = reduced;
    } else if (lp140.reduced != reduced) {
        return bail(__LINE__);
    }
    // local patch 0164: a single GPU backend = device 0 holds the whole row, device 1's list is empty (k1 = 0)
    const bool single = !ggml_backend_is_meta(be);
    if (row_off == 0) {
        lp140.single = single;
    } else if (lp140.single != single) {
        return bail(__LINE__);
    }
    const int nd = single ? 1 : 2;
    ggml_backend_t b[2]; ggml_tensor * part[2] = {}; int64_t nv[2]; int k[2];
    if (single) {
        if (t->data == nullptr || t->buffer == nullptr || ggml_backend_buffer_is_host(t->buffer) || t->ne[1] < n_out ||
                t->nb[1] != (size_t) t->ne[0]*sizeof(float)) {
            return bail(__LINE__);
        }
        b[0] = b[1] = be; part[0] = t; nv[0] = t->ne[0]; nv[1] = 0;
        k[0] = (int) std::min<int64_t>(2*LP140_K, nv[0]); k[1] = 0;   // 0164b: the pair's merged candidate count
    } else {
        const ggml_backend_meta_split_state ss = ggml_backend_meta_tensor_split_state(t);
        if (ggml_backend_meta_n_backends(be) != 2 || ss.axis != GGML_BACKEND_SPLIT_AXIS_0 || ss.n_segments != 1 || ss.nr[0] != 1) {
            return bail(__LINE__);
        }
        for (int j = 0; j < 2; ++j) {
            b[j] = ggml_backend_meta_simple_backend(be, j);
            part[j] = ggml_backend_meta_tensor_part(t, j);
            nv[j] = ss.ne[j];
            k[j] = (int) std::min<int64_t>(LP140_K, nv[j]);
            if (part[j] == nullptr || part[j]->data == nullptr || part[j]->ne[0] != nv[j] || part[j]->ne[1] < n_out ||
                    part[j]->nb[1] != (size_t) nv[j]*sizeof(float)) {
                return bail(__LINE__);
            }
        }
    }
    if (row_off == 0 && (lp140.cap_rows < n_total || lp140.k0 != k[0] || lp140.k1 != k[1] || lp140.b0 != b[0])) {
        lp140.cap_rows = 0;
        const int64_t cap = std::max<int64_t>(64, n_total);
        for (int j = 0; j < 2; ++j) {
            const bool ok = j == 0
                ? lp140_alloc(&lp140.lctx[j], &lp140.lbuf[j], b[j], { { &lp140.lv[j], { GGML_TYPE_F32, k[j]*cap } },
                        { &lp140.li[j], { GGML_TYPE_I32, k[j]*cap } }, { &lp140.rsb[j], { GGML_TYPE_F32, 2*cap } },
                        { &lp140.rv, { GGML_TYPE_F32, k[1]*cap } }, { &lp140.ri, { GGML_TYPE_I32, k[1]*cap } },
                        { &lp140.rrs, { GGML_TYPE_F32, 2*cap } } })
                : lp140_alloc(&lp140.lctx[j], &lp140.lbuf[j], b[j], { { &lp140.lv[j], { GGML_TYPE_F32, k[j]*cap } },
                        { &lp140.li[j], { GGML_TYPE_I32, k[j]*cap } }, { &lp140.rsb[j], { GGML_TYPE_F32, 2*cap } } });
            if (!ok) {
                LLAMA_LOG_WARN("lp140: could not allocate the device list buffers, host sampling\n");
                return bail(__LINE__);
            }
        }
        lp140.cap_rows = cap; lp140.k0 = k[0]; lp140.k1 = k[1]; lp140.b0 = b[0];
        if (single) {   // local patch 0164: device 1's row statistics = the merge identity (max -inf, sum 0), never rewritten
            std::vector<float> id(2*cap);
            for (int64_t r = 0; r < cap; ++r) { id[2*r] = -INFINITY; id[2*r + 1] = 0.0f; }
            ggml_backend_tensor_set(lp140.rrs, id.data(), 0, id.size()*sizeof(float));
        }
    }
    if (lp140.cap_rows < n_total) {
        return bail(__LINE__);
    }
    for (int j = 0; j < nd; ++j) {
        if (!lp140_topk_into(j, b[j], part[j]->data, part[j]->buffer, nv[j], n_out, k[j], lp140.lv[j], lp140.li[j], row_off)) {
            return bail(__LINE__);
        }
        lp140.pb[j] = b[j]; lp140.pdata[j] = part[j]->data; lp140.pbuf[j] = part[j]->buffer; lp140.pnv[j] = nv[j];
    }
    if (single) {   // local patch 0164
        lp140.pb[1] = b[0]; lp140.pdata[1] = nullptr; lp140.pbuf[1] = nullptr; lp140.pnv[1] = 0;
    } else {
        lp140_copy10(b[1], b[0], lp140.lv[1], lp140.rv, row_off*k[1], k[1]*n_out);
        lp140_copy10(b[1], b[0], lp140.li[1], lp140.ri, row_off*k[1], k[1]*n_out);
    }
    if (row_off + n_out == n_total) {
        lp140.off0 = 0; lp140.off1 = (int) nv[0];
        lp140.trunc0 = k[0] < nv[0]; lp140.trunc1 = k[1] < nv[1];
        lp140.n_out = n_total;
        lp140.phys.resize(n_total);
        for (int64_t r = 0; r < n_total; ++r) { lp140.phys[r] = r; }
        lp140.building = false;
        lp140.valid = true;
        // the logits stay readable on the devices until another ubatch runs (decode() clears this, see lp66_flush)
        lp140.parts_valid = row_off == 0;
        lp140.big_epoch = 0;
        lp140.stats_epoch = 0;
    }
    return true;
}

// row statistics (max, sum exp) of every output row, once per decode, only for whom needs them (open chains, logprobs)
bool llama_context::lp140_stats() {
    using rs_t = bool (*)(ggml_backend_t, const float *, int, int, float *);
    static const rs_t frs = lp140_fn<rs_t>("ggml_backend_cuda_lp140_rowstats");
    if (lp140.stats_epoch == lp140.epoch) {
        return true;
    }
    if (frs == nullptr || !lp140.parts_valid || lp140.reduced) {
        return false;
    }
    for (int j = 0; j < (lp140.single ? 1 : 2); ++j) {   // local patch 0164: single = rrs holds the identity
        if (!frs(lp140.pb[j], (const float *) lp140.pdata[j], (int) lp140.pnv[j], (int) lp140.n_out, (float *) lp140.rsb[j]->data)) {
            return false;
        }
    }
    if (!lp140.single) {
        lp140_copy10(lp140.pb[1], lp140.pb[0], lp140.rsb[1], lp140.rrs, 0, 2*lp140.n_out);
    }
    lp140.stats_epoch = lp140.epoch;
    return true;
}

// the wide lists (top-512 per device) for open chains, once per decode; needs the logits still on the devices
bool llama_context::lp140_big() {
    if (lp140.big_epoch == lp140.epoch) {
        return true;
    }
    if (!lp140.parts_valid || lp140.reduced) {
        return false;
    }
    const int64_t n = lp140.n_out;
    int kb[2];
    for (int j = 0; j < 2; ++j) { kb[j] = (int) std::min<int64_t>((lp140.single ? 2 : 1)*LP140_KB, lp140.pnv[j]); }   // 0164b
    if (lp140.cap_big < n || lp140.kb0 != kb[0] || lp140.kb1 != kb[1]) {
        lp140.cap_big = 0;
        const int64_t cap = std::max<int64_t>(16, n);
        for (int j = 0; j < 2; ++j) {
            const bool ok = j == 0
                ? lp140_alloc(&lp140.bctx[j], &lp140.bbuf[j], lp140.pb[j], { { &lp140.lvb[j], { GGML_TYPE_F32, kb[j]*cap } },
                        { &lp140.lib[j], { GGML_TYPE_I32, kb[j]*cap } }, { &lp140.rvb, { GGML_TYPE_F32, kb[1]*cap } },
                        { &lp140.rib, { GGML_TYPE_I32, kb[1]*cap } } })
                : lp140_alloc(&lp140.bctx[j], &lp140.bbuf[j], lp140.pb[j], { { &lp140.lvb[j], { GGML_TYPE_F32, kb[j]*cap } },
                        { &lp140.lib[j], { GGML_TYPE_I32, kb[j]*cap } } });
            if (!ok) {
                return false;
            }
        }
        lp140.cap_big = cap; lp140.kb0 = kb[0]; lp140.kb1 = kb[1];
    }
    for (int j = 0; j < (lp140.single ? 1 : 2); ++j) {   // local patch 0164
        if (!lp140_topk_into(j, lp140.pb[j], lp140.pdata[j], lp140.pbuf[j], lp140.pnv[j], n, kb[j], lp140.lvb[j], lp140.lib[j], 0)) {
            return false;
        }
    }
    if (!lp140.single) {
        lp140_copy10(lp140.pb[1], lp140.pb[0], lp140.lvb[1], lp140.rvb, 0, kb[1]*n);
        lp140_copy10(lp140.pb[1], lp140.pb[0], lp140.lib[1], lp140.rib, 0, kb[1]*n);
    }
    lp140.big_epoch = lp140.epoch;
    return true;
}

// rows [r0, r0 + n) of the merged device lists on the host (device 0's and device 1's lists, raw)
void llama_context::lp140_fetch_rows(int64_t r0, int64_t n, std::vector<float> & v0, std::vector<int32_t> & i0,
                                     std::vector<float> & v1, std::vector<int32_t> & i1) {
    const int k0 = lp140.k0, k1 = lp140.k1;
    v0.resize((size_t) n*k0); i0.resize((size_t) n*k0); v1.resize((size_t) n*k1); i1.resize((size_t) n*k1);
    ggml_backend_tensor_get_async(lp140.b0, lp140.lv[0], v0.data(), (size_t) r0*k0*sizeof(float),   v0.size()*sizeof(float));
    ggml_backend_tensor_get_async(lp140.b0, lp140.li[0], i0.data(), (size_t) r0*k0*sizeof(int32_t), i0.size()*sizeof(int32_t));
    if (k1 > 0) {   // local patch 0164: single mode has no device-1 list
        ggml_backend_tensor_get_async(lp140.b0, lp140.rv, v1.data(), (size_t) r0*k1*sizeof(float),   v1.size()*sizeof(float));
        ggml_backend_tensor_get_async(lp140.b0, lp140.ri, i1.data(), (size_t) r0*k1*sizeof(int32_t), i1.size()*sizeof(int32_t));
    }
    ggml_backend_synchronize(lp140.b0);
}

// local patch 0066 on top of 0140: the host merge of the device lists, only when the host sampler asks for it
void llama_context::lp66_fetch() {
    if (!lp66.lazy) {
        return;
    }
    lp66.lazy = false;
    const int64_t n = lp66.n_out;
    const int k0 = lp140.k0, k1 = lp140.k1;
    std::vector<float> v0, v1; std::vector<int32_t> i0, i1;
    lp140_fetch_rows(0, n, v0, i0, v1, i1);
    std::vector<std::pair<float, int32_t>> m;
    const auto & ids = model.mtp_draft_ids;
    auto tok = [&](int32_t id) { return lp140.reduced ? ids[id] : id; };
    for (int64_t r = 0; r < n; ++r) {
        const int64_t p = lp66.phys[r];
        m.clear();
        float mn0 = INFINITY, mn1 = INFINITY;
        for (int q = 0; q < k0; ++q) { const float v = v0[(size_t) p*k0 + q]; m.emplace_back(v, tok(i0[(size_t) p*k0 + q] + lp140.off0)); mn0 = std::min(mn0, v); }
        for (int q = 0; q < k1; ++q) { const float v = v1[(size_t) p*k1 + q]; m.emplace_back(v, tok(i1[(size_t) p*k1 + q] + lp140.off1)); mn1 = std::min(mn1, v); }
        std::sort(m.begin(), m.end(), [](const auto & x, const auto & y) { return x.first > y.first; });
        lp66.ids[r].resize(m.size()); lp66.vals[r].resize(m.size());
        for (size_t q = 0; q < m.size(); q++) { lp66.vals[r][q] = m[q].first; lp66.ids[r][q] = m[q].second; }
        lp66.dev_min[r] = { lp140.trunc0 ? mn0 : INFINITY, lp140.trunc1 ? mn1 : INFINITY };
    }
}

// vLLM-dialect bans of one output row (local patch 0053: min_tokens, bad_words) - applied on the devices, and to the host row
// whenever the host has it
void llama_context::lp140_apply_bans_host(int64_t lr) {
    const auto it = lp140.bans.find(lr);
    if (it == lp140.bans.end() || logits.data == nullptr) {
        return;
    }
    float * row = logits.data + lr*model.vocab.n_tokens();
    for (llama_token t : it->second) {
        if (t >= 0 && t < (llama_token) model.vocab.n_tokens()) { row[t] = -INFINITY; }
    }
}

void llama_context::lp140_set_bans(int32_t idx, const llama_token * ids, int32_t n) {
    output_reorder();
    int64_t lr;
    try { lr = output_resolve_row(idx); } catch (...) { return; }
    auto & v = lp140.bans[lr];
    v.insert(v.end(), ids, ids + std::max(0, n));
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    if (!lp66.pending) {   // the host row exists already (eager copy or fetched): edit it like 0053 did
        lp140_apply_bans_host(lr);
    }
}

int32_t llama_context::lp140_run(llama_sampler * chain, const int32_t * idxs, int32_t n_rows, const llama_token * prefix,
                                 int32_t draw0, const llama_token * dis, int32_t n_dis, llama_devs_row * out,
                                 std::vector<std::vector<int32_t>> * pen_ids, std::vector<std::vector<int32_t>> * pen_cnt) {
    using fn_t = bool (*)(ggml_backend_t, int, int, const float *, const int32_t *, const float *, const int32_t *,
                          const int32_t *, const float *, const float *, const float *, const float *, const int32_t *, int32_t *);
    using ga_t = bool (*)(ggml_backend_t, const float *, int, int, const int32_t *, const int32_t *, int, float *);
    static const fn_t fs = lp140_fn<fn_t>("ggml_backend_cuda_lp140_sample");
    static const ga_t fg = lp140_fn<ga_t>("ggml_backend_cuda_lp140_gather");
    auto fail = [&](int32_t why) {
        for (int32_t r = 0; r < n_rows; ++r) { out[r].status = why; out[r].n = 0; out[r].selected = -1; out[r].sorted = 0; out[r].draws = 0; }
        return 0;
    };
    if (!lp140_enabled()) { return fail(LLAMA_DEVS_OFF); }
    if (fs == nullptr || fg == nullptr || !lp140.valid) { return fail(LLAMA_DEVS_UNAVAILABLE); }
    if (lp140.materialized && !lp140_check_mode()) { return fail(LLAMA_DEVS_MATERIALIZED); }
    if (n_rows < 1 || n_rows > 256) { return fail(LLAMA_DEVS_ROWS); }
    lp140_plan pl;
    if (!lp140_make_plan(chain, pl)) { return fail(pl.why); }

    if (!output_swaps.empty()) {
        synchronize();   // the rows on the host change places, no copy into them may still be running
    }
    output_reorder();
    std::vector<int32_t> phys(n_rows), lrow(n_rows);
    for (int32_t r = 0; r < n_rows; ++r) {
        int64_t lr = -1;
        try { lr = output_resolve_row(idxs[r]); } catch (...) { lr = -1; }
        if (lr < 0 || lr >= lp140.n_out || lr >= (int64_t) lp140.phys.size() || lp140.phys[lr] >= lp140.n_out) {
            return fail(LLAMA_DEVS_BAD_IDX);
        }
        phys[r] = (int32_t) lp140.phys[lr]; lrow[r] = (int32_t) lr;
    }
    std::vector<llama_token> dsh(dis, dis + std::max(0, n_dis));   // grammar: the same ids for every row of the call
    bool any_bans = false;
    for (int32_t r = 0; r < n_rows; ++r) { any_bans = any_bans || lp140.bans.count(lrow[r]); }

    // an open chain (no top-k before its truncation) needs the wide lists; adjusted tokens are gathered when the proof needs
    // their raw logits (open chains: every adjusted token; closed chains: the tokens the chain raises)
    const bool big = pl.open || pl.wide;
    if (pl.open && !dsh.empty()) { return fail(LLAMA_DEVS_OPEN_GRAMMAR); }
    const bool need_ext = pl.raise || (pl.open && (!pl.bias_ids.empty() || pl.pen_before_close || any_bans));
    if ((big || need_ext) && (!lp140.parts_valid || lp140.reduced)) { return fail(LLAMA_DEVS_NO_PARTS); }
    if (big && !lp140_big()) { return fail(LLAMA_DEVS_NO_PARTS); }
    if (pl.open && !lp140_stats()) { return fail(LLAMA_DEVS_NO_PARTS); }
    const int ext_cap = big ? LP140_EXT_B : LP140_EXT_S;

    // pack: I header (24) | ops (3 per op) | rows (8 per row) | bias ids | per row: pen ids, pen counts, disallowed | extra ids
    auto & I = lp140.hi; auto & FB = lp140.hf; auto & D = lp140.hd;
    I.assign(24, 0); FB.clear(); D.assign(n_rows, 0.0);
    const int n_ops = (int) pl.ops.size();
    I[0] = n_rows; I[1] = n_ops; I[2] = (int) pl.bias_ids.size();
    I[4] = big ? lp140.kb0 : lp140.k0; I[5] = big ? lp140.kb1 : lp140.k1; I[6] = lp140.off0; I[7] = lp140.off1;
    I[8] = big ? lp140.kb0 < lp140.pnv[0] : lp140.trunc0; I[9] = big ? lp140.kb1 < lp140.pnv[1] : lp140.trunc1;
    I[16] = pl.open ? 1 : 0;
    I[10] = (int) I.size();
    for (const auto & op : pl.ops) { I.push_back(op.type); I.push_back(op.i0); I.push_back(op.i1); FB.push_back(op.f0); FB.push_back(op.f1); FB.push_back(op.f2); }
    I[11] = (int) I.size();
    const size_t rows_at = I.size();
    I.resize(I.size() + 8*(size_t) n_rows, 0);
    I[3] = (int) I.size();
    I.insert(I.end(), pl.bias_ids.begin(), pl.bias_ids.end());
    I[12] = (int) FB.size();
    FB.insert(FB.end(), pl.bias_vals.begin(), pl.bias_vals.end());
    std::vector<int32_t> ids, cnt, ds;
    std::vector<int32_t> xrows, xids;   // extra tokens: (phys row, id), concatenated over the rows
    if (pen_ids) { pen_ids->assign(n_rows, {}); pen_cnt->assign(n_rows, {}); }
    for (int32_t r = 0; r < n_rows; ++r) {
        if (!lp140_pen_counts(pl.pen, prefix, prefix ? r : 0, ids, cnt)) {
            return fail(LLAMA_DEVS_PEN_WINDOW);
        }
        int32_t * R = I.data() + rows_at + 8*(size_t) r;
        R[0] = phys[r]; R[1] = (int) I.size(); R[2] = (int) ids.size();
        I.insert(I.end(), ids.begin(), ids.end());
        I.insert(I.end(), cnt.begin(), cnt.end());
        if (pen_ids) { (*pen_ids)[r] = ids; (*pen_cnt)[r] = cnt; }
        ds = dsh;
        const auto bit = lp140.bans.find(lrow[r]);
        if (bit != lp140.bans.end()) { ds.insert(ds.end(), bit->second.begin(), bit->second.end()); }
        std::sort(ds.begin(), ds.end());
        ds.erase(std::unique(ds.begin(), ds.end()), ds.end());
        R = I.data() + rows_at + 8*(size_t) r;
        R[3] = (int) I.size(); R[4] = (int) ds.size();
        I.insert(I.end(), ds.begin(), ds.end());
        R = I.data() + rows_at + 8*(size_t) r;
        R[5] = (int) xids.size(); R[6] = 0;
        if (need_ext) {
            std::vector<int32_t> x;
            for (size_t q = 0; q < pl.bias_ids.size(); ++q) {
                if (pl.open || pl.bias_vals[q] > 0.0f) { x.push_back(pl.bias_ids[q]); }
            }
            if (pl.open ? pl.pen_before_close : pl.pen_raise) { x.insert(x.end(), ids.begin(), ids.end()); }
            if (pl.open) { x.insert(x.end(), ds.begin(), ds.end()); }
            std::sort(x.begin(), x.end());
            x.erase(std::unique(x.begin(), x.end()), x.end());
            if ((int) x.size() > ext_cap) {
                return fail(LLAMA_DEVS_TOO_MANY);
            }
            for (int32_t id : x) { xrows.push_back(phys[r]); xids.push_back(id); }
            R[6] = (int) x.size();
        }
    }
    I[15] = (int) I.size();
    I.insert(I.end(), xids.begin(), xids.end());
    if (pl.dist) { lp140_dist_peek(pl.dist, draw0, n_rows, D.data()); }
    // local patch 0143: the rejection sampler of a speculative verify runs right after (same launch sequence, one download)
    const bool verify = lp140.v_res != nullptr && pl.dist != nullptr && lp140.v_n == n_rows - 1 && lp140.v_n > 0;
    if (verify) {
        I[17] = (int) I.size();
        I.push_back(lp140.v_n); I.push_back(lp140.v_qk);
        I.insert(I.end(), lp140.v_draft, lp140.v_draft + lp140.v_n);
        I.insert(I.end(), lp140.v_qid, lp140.v_qid + (size_t) lp140.v_n*lp140.v_qk);
        I[18] = (int) FB.size();
        FB.insert(FB.end(), lp140.v_qp, lp140.v_qp + (size_t) lp140.v_n*lp140.v_qk);
        I[19] = (int) FB.size();
        FB.insert(FB.end(), lp140.v_u, lp140.v_u + lp140.v_n + 1);
    }
    // the floats go into the same blob (a draw as two floats, high and low): one upload, one download per launch
    I[13] = (int) I.size();
    I.resize(I.size() + FB.size(), 0);
    if (!FB.empty()) { memcpy(I.data() + I[13], FB.data(), FB.size()*sizeof(float)); }
    if (I.size() & 1) { I.push_back(0); }
    I[14] = (int) I.size();
    I.resize(I.size() + 2*D.size(), 0);
    for (size_t r = 0; r < D.size(); ++r) {
        const float u[2] = { (float) D[r], (float) (D[r] - (double) (float) D[r]) };
        memcpy(I.data() + I[14] + 2*r, u, sizeof(u));
    }

    // device buffers (grow only)
    const int outc = big ? LP140_OUT_B : LP140_OUT_S;
    const size_t ni = I.size();
    const size_t no_main = (size_t) n_rows*(5 + outc) + (size_t) n_rows*2*outc;
    const size_t no = no_main + (verify ? 4*(size_t) n_rows : 0);
    if (!lp140.ioctx || lp140.cap_i < ni || lp140.cap_oi < no) {
        lp140.cap_i  = std::max<size_t>(ni*2, 65536);
        lp140.cap_oi = std::max<size_t>(no, 64*(5 + 3*LP140_OUT_S));
        if (!lp140_alloc(&lp140.ioctx, &lp140.iobuf, lp140.b0, { { &lp140.ti, { GGML_TYPE_I32, (int64_t) lp140.cap_i } },
                    { &lp140.toi, { GGML_TYPE_I32, (int64_t) lp140.cap_oi } },
                    { &lp140.tmap, { GGML_TYPE_I32, lp140.reduced ? (int64_t) model.mtp_draft_ids.size() : 1 } } })) {
            lp140.cap_i = lp140.cap_oi = 0;
            return fail(LLAMA_DEVS_LAUNCH);
        }
        lp140.map_set = false;
    }
    if (lp140.reduced && ggml_nelements(lp140.tmap) != (int64_t) model.mtp_draft_ids.size()) {
        return fail(LLAMA_DEVS_UNAVAILABLE);
    }
    if (lp140.reduced && !lp140.map_set) {
        ggml_backend_tensor_set(lp140.tmap, model.mtp_draft_ids.data(), 0, model.mtp_draft_ids.size()*sizeof(int32_t));
        lp140.map_set = true;
    }
    const float * ev0 = nullptr; const float * ev1 = nullptr;
    if (!xids.empty()) {   // gather the extra tokens' raw logits on both devices
        const int64_t nx = (int64_t) xids.size();
        if (lp140.cap_x < nx) {
            const int64_t cap = std::max<int64_t>(1024, 2*nx);
            for (int j = 0; j < 2; ++j) {
                const bool ok = j == 0
                    ? lp140_alloc(&lp140.xctx[j], &lp140.xbuf[j], lp140.pb[j], { { &lp140.xr[j], { GGML_TYPE_I32, cap } },
                            { &lp140.xi[j], { GGML_TYPE_I32, cap } }, { &lp140.xo[j], { GGML_TYPE_F32, cap } },
                            { &lp140.rxo, { GGML_TYPE_F32, cap } } })
                    : lp140_alloc(&lp140.xctx[j], &lp140.xbuf[j], lp140.pb[j], { { &lp140.xr[j], { GGML_TYPE_I32, cap } },
                            { &lp140.xi[j], { GGML_TYPE_I32, cap } }, { &lp140.xo[j], { GGML_TYPE_F32, cap } } });
                if (!ok) {
                    lp140.cap_x = 0;
                    return fail(LLAMA_DEVS_LAUNCH);
                }
            }
            lp140.cap_x = cap;
        }
        for (int j = 0; j < (lp140.single ? 1 : 2); ++j) {   // local patch 0164
            ggml_backend_tensor_set_async(lp140.pb[j], lp140.xr[j], xrows.data(), 0, nx*sizeof(int32_t));
            ggml_backend_tensor_set_async(lp140.pb[j], lp140.xi[j], xids.data(),  0, nx*sizeof(int32_t));
            if (!fg(lp140.pb[j], (const float *) lp140.pdata[j], (int) lp140.pnv[j], j == 0 ? lp140.off0 : lp140.off1,
                    (const int32_t *) lp140.xr[j]->data, (const int32_t *) lp140.xi[j]->data, (int) nx, (float *) lp140.xo[j]->data)) {
                return fail(LLAMA_DEVS_LAUNCH);
            }
        }
        if (!lp140.single) {
            lp140_copy10(lp140.pb[1], lp140.pb[0], lp140.xo[1], lp140.rxo, 0, nx);
        }
        ev0 = (const float *) lp140.xo[0]->data; ev1 = lp140.single ? ev0 : (const float *) lp140.rxo->data;
    }
    ggml_backend_tensor_set_async(lp140.b0, lp140.ti, I.data(), 0, ni*sizeof(int32_t));
    if (!fs(lp140.b0, n_rows, big ? 1 : 0,
            (const float *) (big ? lp140.lvb[0] : lp140.lv[0])->data, (const int32_t *) (big ? lp140.lib[0] : lp140.li[0])->data,
            (const float *) (big ? lp140.rvb : lp140.rv)->data, (const int32_t *) (big ? lp140.rib : lp140.ri)->data,
            lp140.reduced ? (const int32_t *) lp140.tmap->data : nullptr,
            (const float *) lp140.rsb[0]->data, (const float *) lp140.rrs->data, ev0, ev1,
            (const int32_t *) lp140.ti->data, (int32_t *) lp140.toi->data)) {
        return fail(LLAMA_DEVS_LAUNCH);
    }
    if (verify) {
        using fv_t = bool (*)(ggml_backend_t, const int32_t *, const int32_t *, int, int, int32_t *);
        static const fv_t fv = lp140_fn<fv_t>("ggml_backend_cuda_lp143_verify");
        if (fv == nullptr || !fv(lp140.b0, (const int32_t *) lp140.ti->data, (const int32_t *) lp140.toi->data, outc, n_rows,
                                  (int32_t *) lp140.toi->data + no_main)) {
            return fail(LLAMA_DEVS_LAUNCH);
        }
    }
    lp140.hoi.resize(no);
    ggml_backend_tensor_get_async(lp140.b0, lp140.toi, lp140.hoi.data(), 0, no*sizeof(int32_t));
    ggml_backend_synchronize(lp140.b0);
    if (lp140.v_res) {
        lp140.v_res->assign(4*(size_t) n_rows, -1);
        if (verify) {
            std::copy(lp140.hoi.begin() + no_main, lp140.hoi.begin() + no, lp140.v_res->begin());
        }
    }

    int32_t n_ok = 0; bool lead = true;
    const float * of_all = (const float *) (lp140.hoi.data() + (size_t) n_rows*(5 + outc));
    for (int32_t r = 0; r < n_rows; ++r) {
        const int32_t * oi = lp140.hoi.data() + (size_t) r*(5 + outc);
        const float   * of = of_all + (size_t) r*2*outc;
        auto & o = out[r];
        o.status = oi[0]; o.n = oi[1]; o.selected = oi[2]; o.sorted = oi[3]; o.draws = oi[4];
        if (o.status == LLAMA_DEVS_OK && (o.n < 0 || o.n > outc || o.n > LLAMA_DEVS_MAXC || o.selected < 0 || o.selected >= o.n)) {
            o.status = LLAMA_DEVS_LAUNCH;   // never trust a malformed row
        }
        if (o.status == LLAMA_DEVS_OK) {
            for (int32_t t = 0; t < o.n; ++t) {
                o.data[t] = { oi[5 + t], of[t], of[outc + t] };
            }
            n_ok += lead ? 1 : 0;
        } else {
            o.n = 0; o.draws = 0; lead = false;
        }
    }
    return n_ok;
}

void llama_context::lp140_prepare(llama_sampler * chain, const int32_t * idxs, int32_t n_rows, const llama_token * prefix) {
    auto & c = lp140c;
    c.chain = nullptr;
    if (!lp140_enabled() || chain == nullptr || n_rows < 1) {
        return;
    }
    c.rows.resize(n_rows);
    lp140_run(chain, idxs, n_rows, prefix, 0, nullptr, 0, c.rows.data(), &c.pen_ids, &c.pen_cnt);
    lp140_plan pl;
    lp140_make_plan(chain, pl);
    c.has_dist = pl.dist != nullptr;
    if (c.has_dist) { c.rng0 = lp140_dist_rng(pl.dist); }
    c.chain = chain; c.epoch = lp140.epoch;
    c.idxs.assign(idxs, idxs + n_rows);
}

// local patch 0143: prepare with the rejection sampler (draft ids, draft q lists padded to qk, the accept-test draws)
void llama_context::lp140_prepare_verify(llama_sampler * chain, const int32_t * idxs, int32_t n_rows, const llama_token * draft,
                                         int32_t n_draft, const llama_token * qid, const float * qp, int32_t qk, const float * u) {
    lp140.v_draft = draft; lp140.v_n = n_draft; lp140.v_qk = qk; lp140.v_qid = qid; lp140.v_qp = qp; lp140.v_u = u;
    lp140.v_res = &lp140c.ver;
    lp140_prepare(chain, idxs, n_rows, draft);
    lp140.v_res = nullptr;
    if (lp140c.chain == nullptr) {
        lp140c.ver.clear();
    }
}

int32_t llama_context::lp140_verify_row(int32_t idx, int32_t * decision, int32_t * draws_before, int32_t * draws_after, llama_token * resid) {
    const auto & c = lp140c;
    if (c.last_served < 0 || (size_t) c.last_served >= c.idxs.size() || c.idxs[c.last_served] != idx ||
            c.ver.size() < 4*((size_t) c.last_served + 1)) {
        return 0;
    }
    const int32_t * v = c.ver.data() + 4*c.last_served;
    if (v[0] < 0 || v[1] < 0) {
        return 0;
    }
    *decision = v[0]; *draws_before = v[1]; *draws_after = v[2]; *resid = v[3];
    return 1;
}

int32_t llama_context::lp140_sample_ith(llama_sampler * chain, int32_t idx, const llama_token * dis, int32_t n_dis, llama_devs_row * out) {
    auto & c = lp140c;
    c.last_served = -1;
    if (n_dis == 0 && c.chain == chain && c.epoch == lp140.epoch) {
        for (size_t r = 0; r < c.idxs.size(); ++r) {
            if (c.idxs[r] != idx) {
                continue;
            }
            // valid only if the chain is exactly where the prepared row assumed it: penalties window and RNG position
            lp140_plan pl;
            if (c.rows[r].status != LLAMA_DEVS_OK || !lp140_make_plan(chain, pl)) {
                break;
            }
            int32_t d = 0;
            for (size_t q = 0; q < r; ++q) { d += c.rows[q].draws; }
            if ((pl.pen && !lp140_pen_matches(pl.pen, c.pen_ids[r], c.pen_cnt[r])) ||
                (c.has_dist != (pl.dist != nullptr)) || (pl.dist && !lp140_dist_at(pl.dist, c.rng0, d))) {
                break;
            }
            *out = c.rows[r];
            lp140_dist_commit(pl.dist, out->draws);
            c.last_served = (int32_t) r;
            return LLAMA_DEVS_OK;
        }
    }
    lp140_run(chain, &idx, 1, nullptr, 0, dis, n_dis, out, nullptr, nullptr);
    if (out->status == LLAMA_DEVS_OK) {
        lp140_plan pl;
        lp140_make_plan(chain, pl);
        lp140_dist_commit(pl.dist, out->draws);
    }
    return out->status;
}

int32_t llama_context::lp140_candidates(int32_t i, const llama_token ** ids, const float ** vals) {
    output_reorder();
    if (!lp140.valid || (lp140.materialized && !lp140_check_mode())) {
        return -1;
    }
    int64_t r;
    try { r = output_resolve_row(i); } catch (...) { return -1; }
    if (r < 0 || r >= lp140.n_out || r >= (int64_t) lp140.phys.size()) {
        return -1;
    }
    std::vector<float> v0, v1; std::vector<int32_t> i0, i1;
    lp140_fetch_rows(lp140.phys[r], 1, v0, i0, v1, i1);
    std::vector<std::pair<float, int32_t>> m;
    const auto & dids = model.mtp_draft_ids;
    auto tok = [&](int32_t id) { return lp140.reduced ? dids[id] : id; };
    for (size_t q = 0; q < v0.size(); ++q) { m.emplace_back(v0[q], tok(i0[q] + lp140.off0)); }
    for (size_t q = 0; q < v1.size(); ++q) { m.emplace_back(v1[q], tok(i1[q] + lp140.off1)); }
    std::sort(m.begin(), m.end(), [](const auto & x, const auto & y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
    lp140.cand_ids.resize(m.size()); lp140.cand_vals.resize(m.size());
    for (size_t q = 0; q < m.size(); ++q) { lp140.cand_vals[q] = m[q].first; lp140.cand_ids[q] = m[q].second; }
    *ids = lp140.cand_ids.data(); *vals = lp140.cand_vals.data();
    return (int32_t) m.size();
}

// pre-sampling probabilities (server n_probs): the top n raw tokens + token tok, normalized over the whole vocabulary with
// the row statistics; -1 when the device lists cannot prove the top n (the server reads the host row then)
int32_t llama_context::lp140_token_probs(int32_t idx, int32_t n_top, llama_token tok, llama_token_data * out) {
    output_reorder();
    if (!lp140_enabled() || !lp140.valid || lp140.reduced || (lp140.materialized && !lp140_check_mode()) || n_top < 1 ||
            n_top > LP140_K) {
        return -1;
    }
    int64_t r;
    try { r = output_resolve_row(idx); } catch (...) { return -1; }
    if (r < 0 || r >= lp140.n_out || lp140.bans.count(r) || !lp140_stats()) {
        return -1;
    }
    const int64_t p = lp140.phys[r];
    std::vector<float> v0, v1; std::vector<int32_t> i0, i1;
    float st[4];
    ggml_backend_tensor_get_async(lp140.b0, lp140.rsb[0], st,     (size_t) p*2*sizeof(float), 2*sizeof(float));
    ggml_backend_tensor_get_async(lp140.b0, lp140.rrs,    st + 2, (size_t) p*2*sizeof(float), 2*sizeof(float));
    lp140_fetch_rows(p, 1, v0, i0, v1, i1);
    std::vector<std::pair<float, int32_t>> m;
    float f = -INFINITY;
    if (lp140.trunc0) { f = std::max(f, *std::min_element(v0.begin(), v0.end())); }
    if (lp140.trunc1) { f = std::max(f, *std::min_element(v1.begin(), v1.end())); }
    for (size_t q = 0; q < v0.size(); ++q) { m.emplace_back(v0[q], i0[q] + lp140.off0); }
    for (size_t q = 0; q < v1.size(); ++q) { m.emplace_back(v1[q], i1[q] + lp140.off1); }
    std::sort(m.begin(), m.end(), [](const auto & x, const auto & y) { return x.first > y.first || (x.first == y.first && x.second < y.second); });
    if ((int32_t) m.size() < n_top || !(m[n_top - 1].first > f)) {
        return -1;
    }
    const double mx = std::max(st[0], st[2]);
    const double sum = (double) st[1]*exp((double) st[0] - mx) + (double) st[3]*exp((double) st[2] - mx);
    auto prob = [&](float l) { return (float) (exp((double) l - mx)/sum); };
    int32_t w = 0;
    bool have_tok = false;
    for (int32_t q = 0; q < n_top; ++q) {
        out[w++] = { m[q].second, m[q].first, prob(m[q].first) };
        have_tok = have_tok || m[q].second == tok;
    }
    if (!have_tok && tok >= 0) {
        for (size_t q = n_top; q < m.size(); ++q) {
            if (m[q].second == tok) { out[w++] = { tok, m[q].first, prob(m[q].first) }; have_tok = true; break; }
        }
        if (!have_tok) {
            return -1;
        }
    }
    return w;
}
