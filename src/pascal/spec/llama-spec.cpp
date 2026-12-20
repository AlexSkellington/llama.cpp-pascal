// MTP draft chain on the devices (local patch 0137, MTP step timing), Alex_C.T Pascal fork, D5 category "spec".
// Moved verbatim from src/llama-context.cpp; see docs/backend/pascal/spec.md.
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
#include "pascal/sampling/llama-sampling.h" // D5: device sampling (0045/0066/0140/0164) lives in src/pascal/sampling/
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
#include "pascal/spec/llama-spec.h"

// ---- local patch 0137 ----------------------------------------------------------------------------------------------
bool mtp_tm_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_MTP_STEP_TIMING"); return e && atoi(e) != 0; }();
    return on;
}

// adds the time since the last mark to the phase; sync = wait for the devices first (the scheds only, no perf counters)
void llama_context::mtp_tm_mark(int phase, bool sync) {
    if (mtp_tm.b < 0) {
        return;
    }
    if (sync && sched) {
        ggml_backend_sched_synchronize(sched.get());
        if (lane_other.sched) {
            ggml_backend_sched_synchronize(lane_other.sched.get());
        }
        for (auto & s : lp85_pool) {
            ggml_backend_sched_synchronize(s.sched.get());
        }
    }
    const int64_t t = ggml_time_us();
    mtp_tm.us[mtp_tm.b][phase] += t - mtp_tm.last;
    mtp_tm.last = t;
}

int32_t llama_context::mtp_tm_get(int64_t * out, int32_t n, bool reset) {
    if (!mtp_tm_enabled() || out == nullptr || n < 2*MTP_TM_N + 6) {
        return 0;
    }
    int32_t k = 0;
    for (int b = 0; b < 2; ++b) {
        for (int p = 0; p < MTP_TM_N; ++p) {
            out[k++] = mtp_tm.us[b][p];
        }
    }
    out[k++] = mtp_tm.n_dec[0];     out[k++] = mtp_tm.n_dec[1];
    out[k++] = mtp_tm.n_tok[0];     out[k++] = mtp_tm.n_tok[1];
    out[k++] = mtp_tm.n_rebuild[0]; out[k++] = mtp_tm.n_rebuild[1];
    if (reset) {
        const int64_t last = mtp_tm.last;
        const int     b    = mtp_tm.b;
        mtp_tm = {};
        mtp_tm.last = last;
        mtp_tm.b    = b;
    }
    return k;
}

bool llama_context::lp137_init() {
    if (model.mtp_draft_ids.empty() || model.tok_embd == nullptr || model.tok_embd->buffer == nullptr ||
            !ggml_backend_buffer_is_host(model.tok_embd->buffer) || model.tok_embd->data == nullptr) {
        return false;
    }
    if (model.lp137_embd == nullptr) {
        const ggml_tensor * te  = model.tok_embd;
        const uint32_t      il  = model.hparams.n_layer();
        if (il >= model.layers.size() || model.layers[il].nextn.eh_proj == nullptr || model.layers[il].nextn.eh_proj->buffer == nullptr) {
            return false;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(model.layers[il].nextn.eh_proj->buffer);
        const int64_t K = (int64_t) model.mtp_draft_ids.size();
        ggml_init_params ip = { 4*ggml_tensor_overhead(), nullptr, true };
        model.lp137_ctx  = ggml_init(ip);
        model.lp137_embd = ggml_new_tensor_2d(model.lp137_ctx, te->type, te->ne[0], K + 1);
        ggml_set_name(model.lp137_embd, "lp137.draft_embd");
        model.lp137_tok = ggml_new_tensor_1d(model.lp137_ctx, GGML_TYPE_I32, 1);
        ggml_set_name(model.lp137_tok, "lp137.draft_tok");
        model.lp137_h = ggml_new_tensor_2d(model.lp137_ctx, GGML_TYPE_F32, model.hparams.n_embd_out(), 1); // 0159: hc models
        ggml_set_name(model.lp137_h, "lp137.draft_h");
        model.lp137_buf = ggml_backend_alloc_ctx_tensors_from_buft(model.lp137_ctx, buft);
        if (model.lp137_buf == nullptr) {
            ggml_free(model.lp137_ctx);
            model.lp137_ctx = nullptr; model.lp137_embd = nullptr; model.lp137_tok = nullptr; model.lp137_h = nullptr;
            LLAMA_LOG_WARN("lp137: could not allocate the draft embedding table, chain off\n");
            return false;
        }
        const size_t rb = ggml_row_size(te->type, te->ne[0]);
        std::vector<uint8_t> tmp(rb*(size_t) (K + 1), 0);
        for (int64_t r = 0; r < K; r++) {
            memcpy(tmp.data() + (size_t) r*rb, (const uint8_t *) te->data + (size_t) model.mtp_draft_ids[r]*te->nb[1], rb);
        }
        ggml_backend_tensor_set(model.lp137_embd, tmp.data(), 0, tmp.size());
        model.lp137_rev.assign((size_t) te->ne[1], -1);
        for (int64_t r = 0; r < K; r++) {
            model.lp137_rev[model.mtp_draft_ids[r]] = (int32_t) r;
        }
        model.lp137_spare_id = -1;
        LLAMA_LOG_INFO("lp137: draft-vocabulary embeddings on the devices: %lld rows, %.1f MiB per copy\n",
                (long long) K + 1, tmp.size()/1048576.0);
    }
    cparams.lp137 = true;
    return true;
}

llama_token llama_context::lp137_token(llama_token id) {
    if (!cparams.lp137 || model.lp137_embd == nullptr) {
        return id;
    }
    const int32_t r = id >= 0 && id < (llama_token) model.lp137_rev.size() ? model.lp137_rev[id] : -1;
    if (r >= 0) {
        return r;
    }
    const int64_t K = (int64_t) model.mtp_draft_ids.size();
    if (model.lp137_spare_id != id) { // a token outside the draft vocabulary: load its row into the spare slot
        const ggml_tensor * te = model.tok_embd;
        const size_t rb = ggml_row_size(te->type, te->ne[0]);
        ggml_backend_tensor_set(model.lp137_embd, (const uint8_t *) te->data + (size_t) id*te->nb[1], (size_t) K*rb, rb);
        model.lp137_spare_id = id;
    }
    return (llama_token) K;
}

llama_token llama_context::lp137_row_token(int32_t row) {
    const int64_t K = (int64_t) model.mtp_draft_ids.size();
    if (row >= 0 && row < K) {
        return model.mtp_draft_ids[row];
    }
    return row == K ? model.lp137_spare_id : -1;
}

void llama_context::lp137_set_step(int step, float u) {
    cparams.lp137_step = step;
    cparams.lp137_u    = u;
    if (step == 1) {
        lp137b.failed = false;
    }
}

bool llama_context::lp137_feed(llama_token row, const float * h, int32_t n_embd) {
    if (model.lp137_tok == nullptr || model.lp137_h == nullptr || n_embd != (int32_t) model.lp137_h->ne[0]) {
        return false;
    }
    // local patch 0161: stage B samples on the meta (tensor-split) backend only; refuse before any chained decode, so a
    // single-device draft drafts step by step (a failed chain leaves its KV behind in a hybrid memory)
    if (model.lp137_buf == nullptr || !ggml_backend_buffer_is_meta(model.lp137_buf)) {
        return false;
    }
    if (h == nullptr) {
        return true; // check only: a folded first step reads its row and h from the batch (LLAMA_MTP_OPT_FOLD_CATCHUP)
    }
    ggml_backend_tensor_set(model.lp137_tok, &row, 0, sizeof(row));
    ggml_backend_tensor_set(model.lp137_h, h, 0, (size_t) n_embd*sizeof(float));
    return true;
}

#define LP137_MAXSTEP 8
#define LP137_K       10

bool llama_context::lp137_sample(ggml_tensor * t_logits, ggml_tensor * t_h) {
    using fn_t = bool (*)(ggml_backend_t, const float *, const int32_t *, int, int, const float *, const int32_t *, int, int,
                          int, float, int32_t *, int32_t *, int32_t *, float *);
    static const fn_t fs = [] {
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        return reg ? (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_lp137_sample") : (fn_t) nullptr;
    }();
    const int step = cparams.lp137_step;
    ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched_cur(), t_logits);
    if (fs == nullptr || t_h == nullptr || be == nullptr || !ggml_backend_is_meta(be) || step < 1 || step > LP137_MAXSTEP ||
            t_logits->type != GGML_TYPE_F32 || t_logits->ne[1] != 1 || model.lp137_tok == nullptr || model.lp137_h == nullptr) {
        return false;
    }
    const size_t n_dev = ggml_backend_meta_n_backends(be);
    const ggml_backend_meta_split_state ss = ggml_backend_meta_tensor_split_state(t_logits);
    const ggml_backend_meta_split_state sh = ggml_backend_meta_tensor_split_state(t_h);
    if (n_dev != 2 || ss.axis != GGML_BACKEND_SPLIT_AXIS_0 || ss.n_segments != 1 || ss.nr[0] != 1 ||
            sh.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED || t_h->ne[1] != 1) {
        return false;
    }
    constexpr int K = LP137_K;
    if (lp137b.galloc.empty()) {
        lp137b.galloc.assign(n_dev, nullptr); lp137b.ctx.assign(n_dev, nullptr); lp137b.buf.assign(n_dev, nullptr);
        lp137b.rv.assign(n_dev, nullptr); lp137b.ri.assign(n_dev, nullptr); lp137b.orow.assign(n_dev, nullptr);
        lp137b.oids.assign(n_dev, nullptr); lp137b.op.assign(n_dev, nullptr);
        lp137b.pk.assign(n_dev, nullptr); lp137b.rpk.assign(n_dev, nullptr);
        for (size_t j = 0; j < n_dev; j++) {
            ggml_backend_t b = ggml_backend_meta_simple_backend(be, j);
            ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
            lp137b.ctx[j]  = ggml_init(ip);
            lp137b.pk[j]   = ggml_new_tensor_1d(lp137b.ctx[j], GGML_TYPE_F32, 2*K);
            lp137b.rpk[j]  = ggml_new_tensor_1d(lp137b.ctx[j], GGML_TYPE_F32, 2*K);
            lp137b.rv[j]   = ggml_new_tensor_3d(lp137b.ctx[j], GGML_TYPE_F32, 1, K, 1);
            lp137b.ri[j]   = ggml_new_tensor_2d(lp137b.ctx[j], GGML_TYPE_I32, K, 1);
            lp137b.orow[j] = ggml_new_tensor_1d(lp137b.ctx[j], GGML_TYPE_I32, LP137_MAXSTEP);
            lp137b.oids[j] = ggml_new_tensor_1d(lp137b.ctx[j], GGML_TYPE_I32, LP137_MAXSTEP*K);
            lp137b.op[j]   = ggml_new_tensor_1d(lp137b.ctx[j], GGML_TYPE_F32, LP137_MAXSTEP*K);
            lp137b.buf[j]  = ggml_backend_alloc_ctx_tensors(lp137b.ctx[j], b);
            lp137b.galloc[j] = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
            if (j == 0) {
                lp137b.b0 = b;
            }
            if (lp137b.buf[j] == nullptr) {
                return false;
            }
        }
    }
    // LLAMA_MTP_OPT_PICK_FUSED=1: one top-K kernel per device writes [K values | K ids] packed, one peer copy per
    // direction, then the same merge-and-draw kernel. Same candidate set (value desc, ties by smaller index)
    {
        static const bool opt_fused = [] { const char * e = getenv("LLAMA_MTP_OPT_PICK_FUSED"); return e && atoi(e) != 0; }();
        using tk_t = bool (*)(ggml_backend_t, const float *, int, int, float *);
        static const tk_t ftk = [] {
            ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
            return reg ? (tk_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_lp137_topk") : (tk_t) nullptr;
        }();
        if (opt_fused && ftk != nullptr && lp137b.pk.size() == n_dev && lp137b.pk[0] != nullptr) {
            const float * part_d[2] = {};
            int64_t foff[2] = {}; int64_t fo = 0; int64_t fnv[2] = {};
            for (size_t j = 0; j < n_dev; j++) {
                ggml_tensor * part = ggml_backend_meta_tensor_part(t_logits, j);
                fnv[j] = ss.ne[j];
                foff[j] = fo; fo += fnv[j];
                if (part == nullptr || part->ne[0] != fnv[j] || part->data == nullptr || part->nb[1] != (size_t) fnv[j]*sizeof(float) ||
                        fnv[j] < K || fnv[j] > INT32_MAX) {
                    return false;
                }
                part_d[j] = (const float *) part->data;
            }
            for (size_t j = 0; j < n_dev; j++) {
                if (!ftk(ggml_backend_meta_simple_backend(be, j), part_d[j], (int) fnv[j], K, (float *) lp137b.pk[j]->data)) {
                    return false;
                }
            }
            for (size_t j = 0; j < n_dev; j++) {
                const size_t q = 1 - j;
                ggml_backend_tensor_copy_async(ggml_backend_meta_simple_backend(be, q), ggml_backend_meta_simple_backend(be, j), lp137b.pk[q], lp137b.rpk[j]);
            }
            for (size_t j = 0; j < n_dev; j++) {
                const size_t q = 1 - j;
                ggml_backend_t b = ggml_backend_meta_simple_backend(be, j);
                const float * own = (const float *) lp137b.pk[j]->data;
                const float * oth = (const float *) lp137b.rpk[j]->data;
                int32_t * tok = (int32_t *) ggml_backend_meta_tensor_part(model.lp137_tok, j)->data;
                if (!fs(b, own, (const int32_t *) (own + K), K, (int) foff[j], oth, (const int32_t *) (oth + K), K, (int) foff[q],
                        K, cparams.lp137_u, tok, (int32_t *) lp137b.orow[j]->data + (step - 1),
                        (int32_t *) lp137b.oids[j]->data + (step - 1)*K, (float *) lp137b.op[j]->data + (step - 1)*K)) {
                    return false;
                }
                ggml_backend_tensor_copy_async(b, b, ggml_backend_meta_tensor_part(t_h, j), ggml_backend_meta_tensor_part(model.lp137_h, j));
            }
            return true;
        }
    }

    // 1) local top-K of each device's vocabulary part (no host copy)
    ggml_tensor * tv[2] = {}; ggml_tensor * ti[2] = {}; int64_t off[2] = {}; int64_t o = 0;
    for (size_t j = 0; j < n_dev; j++) {
        ggml_tensor * part = ggml_backend_meta_tensor_part(t_logits, j);
        const int64_t nv = ss.ne[j];
        off[j] = o; o += nv;
        if (part == nullptr || part->ne[0] != nv || part->data == nullptr || part->nb[1] != (size_t) nv*sizeof(float) || nv < K) {
            return false;
        }
        ggml_backend_t b = ggml_backend_meta_simple_backend(be, j);
        // LLAMA_MTP_OPT_SAMPLE_CACHE=1: same ops, built and allocated once per (device, logits buffer), each with its own
        // allocator so that no cached graph moves; the step only launches it
        static const bool opt_tk_cache = [] { const char * e = getenv("LLAMA_MTP_OPT_SAMPLE_CACHE"); return e && atoi(e) != 0; }();
        if (opt_tk_cache) {
            constexpr size_t TK_MAX = 8;
            if (lp137b.tk.capacity() < TK_MAX) {
                lp137b.tk.reserve(TK_MAX);
            }
            decltype(lp137b.tk)::value_type * hit = nullptr;
            for (auto & c : lp137b.tk) {
                if (c.j == j && c.data == part->data && c.nv == nv) {
                    hit = &c;
                    break;
                }
            }
            if (hit == nullptr && lp137b.tk.size() < TK_MAX) {
                ggml_init_params cip = { 8*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
                decltype(lp137b.tk)::value_type e;
                e.j    = j;
                e.data = part->data;
                e.nv   = nv;
                e.gc   = ggml_init(cip);
                e.a    = ggml_new_tensor_2d(e.gc, GGML_TYPE_F32, nv, 1);
                e.a->data = part->data; e.a->buffer = part->buffer;
                e.ti   = ggml_top_k(e.gc, e.a, K);
                e.tv   = ggml_get_rows(e.gc, ggml_reshape_3d(e.gc, e.a, 1, nv, 1), e.ti);
                e.gf   = ggml_new_graph_custom(e.gc, 16, false);
                ggml_build_forward_expand(e.gf, e.tv);
                e.ga   = ggml_gallocr_new(ggml_backend_get_default_buffer_type(b));
                if (e.ga == nullptr || !ggml_gallocr_alloc_graph(e.ga, e.gf)) {
                    if (e.ga) { ggml_gallocr_free(e.ga); }
                    ggml_free(e.gc);
                    return false;
                }
                lp137b.tk.push_back(e);
                hit = &lp137b.tk.back();
            }
            if (hit != nullptr) {
                hit->a->buffer = part->buffer;
                ti[j] = hit->ti;
                tv[j] = hit->tv;
                if (ggml_backend_graph_compute_async(b, hit->gf) != GGML_STATUS_SUCCESS) {
                    return false;
                }
                continue;
            }
        }
        ggml_init_params ip = { 8*ggml_tensor_overhead() + ggml_graph_overhead_custom(16, false), nullptr, true };
        ggml_context * gc = ggml_init(ip);
        lp137b.pending.push_back(gc);
        ggml_tensor * a = ggml_new_tensor_2d(gc, GGML_TYPE_F32, nv, 1);
        a->data = part->data; a->buffer = part->buffer;
        ti[j] = ggml_top_k(gc, a, K);
        tv[j] = ggml_get_rows(gc, ggml_reshape_3d(gc, a, 1, nv, 1), ti[j]);
        ggml_cgraph * gf = ggml_new_graph_custom(gc, 16, false);
        ggml_build_forward_expand(gf, tv[j]);
        if (!ggml_gallocr_alloc_graph(lp137b.galloc[j], gf) || ggml_backend_graph_compute_async(b, gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    // 2) every device receives the other device's list
    for (size_t j = 0; j < n_dev; j++) {
        const size_t q = 1 - j;
        ggml_backend_tensor_copy_async(ggml_backend_meta_simple_backend(be, q), ggml_backend_meta_simple_backend(be, j), tv[q], lp137b.rv[j]);
        ggml_backend_tensor_copy_async(ggml_backend_meta_simple_backend(be, q), ggml_backend_meta_simple_backend(be, j), ti[q], lp137b.ri[j]);
    }
    // 3) the same draw on both devices -> the next step's token row; 4) the step's hidden state for the next step
    for (size_t j = 0; j < n_dev; j++) {
        const size_t q = 1 - j;
        ggml_backend_t b = ggml_backend_meta_simple_backend(be, j);
        int32_t * tok = (int32_t *) ggml_backend_meta_tensor_part(model.lp137_tok, j)->data;
        if (!fs(b, (const float *) tv[j]->data, (const int32_t *) ti[j]->data, K, (int) off[j],
                (const float *) lp137b.rv[j]->data, (const int32_t *) lp137b.ri[j]->data, K, (int) off[q],
                K, cparams.lp137_u, tok, (int32_t *) lp137b.orow[j]->data + (step - 1),
                (int32_t *) lp137b.oids[j]->data + (step - 1)*K, (float *) lp137b.op[j]->data + (step - 1)*K)) {
            return false;
        }
        ggml_backend_tensor_copy_async(b, b, ggml_backend_meta_tensor_part(t_h, j), ggml_backend_meta_tensor_part(model.lp137_h, j));
    }
    return true;
}

bool llama_context::lp137_results(int32_t n, int32_t * rows, int32_t * ids, float * p, int32_t k) {
    synchronize();
    for (auto * gc : lp137b.pending) {
        ggml_free(gc);
    }
    lp137b.pending.clear();
    if (lp137b.failed || lp137b.orow.empty() || n < 1 || n > LP137_MAXSTEP || k != LP137_K) {
        return false;
    }
    // LLAMA_MTP_OPT_RESULTS_ASYNC=1: the reads are queued on device 0 and waited for once (3 stream syncs -> 1), and a
    // greedy round (ids == nullptr) reads the rows only. Same bytes
    static const bool opt_async = [] { const char * e = getenv("LLAMA_MTP_OPT_RESULTS_ASYNC"); return e && atoi(e) != 0; }();
    if (opt_async && lp137b.b0 != nullptr) {
        ggml_backend_tensor_get_async(lp137b.b0, lp137b.orow[0], rows, 0, (size_t) n*sizeof(int32_t));
        if (ids != nullptr && p != nullptr) {
            ggml_backend_tensor_get_async(lp137b.b0, lp137b.oids[0], ids, 0, (size_t) n*k*sizeof(int32_t));
            ggml_backend_tensor_get_async(lp137b.b0, lp137b.op[0],   p,   0, (size_t) n*k*sizeof(float));
        }
        ggml_backend_synchronize(lp137b.b0);
        return true;
    }
    if (ids == nullptr || p == nullptr) {
        return false;
    }
    ggml_backend_tensor_get(lp137b.orow[0], rows, 0, (size_t) n*sizeof(int32_t));
    ggml_backend_tensor_get(lp137b.oids[0], ids,  0, (size_t) n*k*sizeof(int32_t));
    ggml_backend_tensor_get(lp137b.op[0],   p,    0, (size_t) n*k*sizeof(float));
    return true;
}
