// Decode slots, lane reserve and KV-unified floor (local patches 0087, 0187, 0198, KV-UNIFIED-SIZING), Alex_C.T Pascal fork, D5 category "fit".
// Moved verbatim from src/llama-context.cpp; see docs/backend/pascal/fit.md.
#include "ggml-pascal-host-modes.h"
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
#include "pascal/spec/llama-spec.h" // D5: MTP draft chain on the devices (local patch 0137, MTP step timing) lives in src/pascal/spec/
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
#include "pascal/fit/llama-fit.h"

// local patch 0187 (issue #45). A 0085 slot of a short main-decoder batch (LLAMA_LP0085_MAIN) used to get its scheduler,
// and the scheduler its compute buffers, on the first decode of that batch shape, and the buffers grew with the KV
// length (about 21 MiB per batch token and device for Qwen4 at 262k). Neither was part of the load-time reservation
// or of the memory breakdown, so a long session ran a device out of memory.
// The slots are now created here. Each is reserved for one batch size (its capacity) at the full context, small sizes
// first; the size of a slot is measured before anything is allocated (a failed device allocation aborts under tensor
// split), and slots are added while they stay inside LLAMA_LP0187_MIB per device buffer type (default 384) and leave
// LLAMA_LP0187_KEEP_MIB free on every GPU (default 768). Local patch 0187f: the budget no longer applies by default (the
// auto-fit always, a fixed ctx-size unless LLAMA_LP0187_FIXED=0), and a slot that still does not fit is warned about at load
// (LLAMA_LP0187_STRICT=1: context creation fails instead). Decoding only hands out these slots: a shape takes a slot
// whose capacity holds it, else the batch runs on the main scheduler. LLAMA_LP0187=0 restores the lazy slots.
// local patch 0198: a slot sized for the full context outgrows the budget at a large context (Qwen4 at 671k and more: 0 of
// 14 slots), and then short chats lose the slots too. LLAMA_LP0187_KV=N reserves the slots for a KV length of at most N;
// while the KV length is above N the batch runs on the main scheduler, as it does today with no slot. Default 0 = off.

// a worst-case graph on an empty scheduler, nothing split or allocated yet. A graph can be split only once: the split puts
// its input copies into the graph, and a reset forgets the backends that the builder has set
ggml_cgraph * llama_context::lp87_build(ggml_backend_sched_t s, uint32_t n_batch, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx) {
    ggml_backend_sched_reset(s);

    const auto save_n_outputs = this->n_outputs;
    const auto save_active    = sched_active;

    this->n_outputs = n_outputs;
    sched_active    = s;   // graph_params() gives sched_cur() to the graph builder

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_batch / n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = save_n_outputs;
    sched_active    = save_active;

    return gf;
}

ggml_cgraph * llama_context::lp87_graph(ggml_backend_sched_t s, uint32_t n_tokens, const llama_memory_context_i * mctx, size_t * sizes,
        ggml_gallocr_t arena) {
    // as in graph_reserve(): the full memory context holds every sequence, so the batch is a whole number of tokens per
    // sequence (a slot of capacity n is reserved for n tokens rounded up to the number of sequences)
    const uint32_t n_seqs  = std::max<uint32_t>(1, cparams.n_seq_max);
    const uint32_t n_batch = ((n_tokens + n_seqs - 1) / n_seqs) * n_seqs;

    auto * gf = lp87_build(s, n_batch, n_seqs, n_batch, mctx);
    if (!gf) {
        return nullptr;
    }
    if (sizes) {
        ggml_backend_sched_reserve_size(s, gf, sizes);
        return gf;
    }
    if (arena) {   // local patch 0188: inside the shared arena, never a buffer of its own
        return ggml_backend_sched_reserve_arena(s, gf, arena) ? gf : nullptr;
    }
    return ggml_backend_sched_reserve(s, gf) ? gf : nullptr;
}

void llama_context::lp87_reserve() {
    static const bool off = [] { const char * e = getenv("LLAMA_LP0187"); return !PASCAL_ON("0187", !(e && atoi(e) == 0)); }();
    static const size_t budget = [] { const char * e = getenv("LLAMA_LP0187_MIB");      return (size_t) (e ? std::max(0, atoi(e)) : 384) * 1024 * 1024; }();
    static const size_t keep   = [] { const char * e = getenv("LLAMA_LP0187_KEEP_MIB"); return (size_t) (e ? std::max(0, atoi(e)) : 768) * 1024 * 1024; }();
    const auto gt = ctx_type_to_graph_type(cparams.ctx_type);

    const bool active = ggml_pascal_fit_decode_on() && !(off || lane_active != 0 || lp85_slots() <= 0 || !lp85_main() || !memory || cparams.training ||
            (gt != LLM_GRAPH_TYPE_DEFAULT && gt != LLM_GRAPH_TYPE_DECODER));

    // a later reserve on the same scheduler (sampler, adapter or thread change: sched_new() kept the pool) keeps the
    // slots: they do not depend on what changed, and reserving them again would compete with what was allocated since
    if (active && lp87_on && lp87_n > 0 && (int) lp85_pool.size() == lp87_n && !model.no_alloc()) {
        for (auto & s : lp85_pool) {
            s.gf_res->reset();
            s.alloced   = nullptr;
            s.gtype     = -1;
            s.n_tokens  = 0;
            s.n_outputs = 0;
            ggml_backend_sched_reset(s.sched.get());
        }
        sched_active = nullptr;
        return;
    }

    lp87_on = false;
    lp87_n  = 0;
    lp87_kv = 0;
    lp87_exp_size.assign(backend_ptrs.size(), 0);
    lp87_short.assign(backend_ptrs.size(), 0);
    lp87_missing = 0;

    if (!active) {
        return;
    }

    // slots of an earlier reserve are released before the free device memory is read
    lp85_pool.clear();
    lp88_arena.reset();   // local patch 0188: after the slots that borrow its buffers
    sched_active = nullptr;

    // the batch sizes a slot can serve (process_ubatch), all rows as outputs: small sizes first, then a second slot of
    // each (a verify batch and a prompt tail of the same size differ in their output count), then the large ones
    const uint32_t n_lim = std::min(std::min(lp85_main_all() ? 8u : 4u, cparams.n_ctx),
                                    std::min(cparams.n_outputs_max, cparams.n_outputs_max_per_seq));
    const uint32_t n_min = lp85_main_all() ? 1u : 2u;
    std::vector<uint32_t> ladder;
    for (int rep = 0; rep < 2; ++rep) {
        for (uint32_t n = n_min; n <= std::min(n_lim, 4u); ++n) { ladder.push_back(n); }
    }
    for (int rep = 0; rep < 2; ++rep) {
        for (uint32_t n = n_lim; n > 4; --n) { ladder.push_back(n); }
    }
    if ((int) ladder.size() > lp85_slots()) {
        ladder.resize(lp85_slots());
    }
    if (ladder.empty()) {
        return;
    }

    // local patch 0198: the cap is read when the full memory context is created, so it is set around that call only
    static const uint32_t kv_cap = [] { const char * e = getenv("LLAMA_LP0187_KV"); return (uint32_t) (e ? std::max(0, atoi(e)) : 0); }();
    // a multiple of the largest decode pad (LLAMA_KV_PAD_DECODE), so a KV length within the cap stays within it once padded
    uint32_t kv_pad = 256;
    while (kv_pad < llama_kv_pad_decode()) {
        kv_pad *= 2;
    }
    const uint32_t kv_slots = kv_cap > 0 ? GGML_PAD(kv_cap, kv_pad) : 0;
    const bool     kv_short = kv_slots > 0 && kv_slots < cparams.n_ctx_seq && PASCAL_ON("0198", true);
    if (kv_short) {
        PASCAL_FIRED("0198");
        llama_memory_reserve_cap_set(kv_slots);
    }
    llama_memory_context_ptr mctx = memory->init_full();
    llama_memory_reserve_cap_set(0);
    if (!mctx) {
        return;
    }

    // local patch 0188: the slots never compute at the same time (one ubatch at a time, all on lane 0), so they share one
    // set of compute buffers sized for the largest of them. Not with pipeline parallelism: its input copies are guarded
    // by per-scheduler events. LLAMA_LP0188=0 gives every slot its own buffers (0187).
    static const bool lp88_on = [] { const char * e = getenv("LLAMA_LP0188"); return PASCAL_ON("0188", !(e && atoi(e) == 0)); }();
    const bool share = ggml_pascal_meta_memory_on() && lp88_on && !sched_params_cur.parallel;
    if (share) {
        PASCAL_FIRED("0188");
        PASCAL_FIRED_MODE("meta-memory", "auto");
    }
    const size_t n_be = backend_ptrs.size();
    ggml_gallocr_ptr arena(share ? ggml_gallocr_new_n(backend_buft.data(), (int) n_be) : nullptr);

    // what one slot of each capacity takes, per backend, without allocating (0188: and the arena plan that holds them all)
    std::map<uint32_t, std::vector<size_t>> need;
    ggml_backend_sched_ptr probe(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), n_be,
            sched_params_cur.max_nodes, sched_params_cur.parallel, sched_params_cur.op_offload));
    for (uint32_t n : ladder) {
        if (need.count(n)) {
            continue;
        }
        std::vector<size_t> sizes(n_be, 0);
        ggml_cgraph * gf_probe = lp87_graph(probe.get(), n, mctx.get(), sizes.data());
        if (!gf_probe) {
            gf_res_reserve->reset();
            return;
        }
        need[n] = sizes;
        // LLAMA_LP0187_LOG=<MiB>: per capacity, the slot size per backend and every graph tensor of at least that many MiB
        // (allocation size on its backend's buffer type, so extra space such as the F16 K/V copies of flash attention
        // counts), to see which tensors of a decode graph grow with the KV length
        static const int log_mib = [] { const char * e = getenv("LLAMA_LP0187_LOG"); return e ? std::max(1, atoi(e)) : 0; }();
        if (log_mib > 0) {
            for (size_t i = 0; i < n_be; ++i) {
                LLAMA_LOG_WARN("%s: lp87-log cap %u: %s needs %.2f MiB\n", __func__, n, ggml_backend_buft_name(backend_buft[i]), sizes[i] / 1048576.0);
            }
            for (int j = 0; j < ggml_graph_n_nodes(gf_probe); ++j) {
                ggml_tensor * t = ggml_graph_node(gf_probe, j);
                if (t->view_src != nullptr || t->data != nullptr) {
                    continue;
                }
                ggml_backend_t be = ggml_backend_sched_get_tensor_backend(probe.get(), t);
                if (be == nullptr) {
                    continue;
                }
                const size_t sz = ggml_backend_buft_get_alloc_size(ggml_backend_get_default_buffer_type(be), t);
                if (sz >= (size_t) log_mib * 1048576) {
                    LLAMA_LOG_WARN("%s: lp87-log cap %u: %-24s %-12s %s [%lld, %lld, %lld, %lld] %.2f MiB on %s\n", __func__, n,
                            t->name, ggml_op_desc(t), ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                            (long long) t->ne[2], (long long) t->ne[3], sz / 1048576.0, ggml_backend_name(be));
                }
            }
        }
        if (arena) {
            ggml_backend_sched_arena_fit(probe.get(), arena.get());
        }
    }
    gf_res_reserve->reset();

    // the smallest free memory of the GPUs: a device buffer of a tensor-split model takes its size on every one of them
    size_t gpu_free = SIZE_MAX;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            if (total > 0) {
                gpu_free = std::min(gpu_free, free);
            }
        }
    }

    // local patch 0187f: a fixed reservation ignores the budget: always with the auto-fit (cparams.decode_slots_fixed), and
    // by default with a fixed ctx-size too (LLAMA_LP0187_FIXED=0 restores the budget rule there)
    const bool fixed = llama_decode_reserve_fixed(cparams.decode_slots_fixed, getenv("LLAMA_LP0187_FIXED"));
    std::vector<bool> host(n_be, false);
    for (size_t i = 0; i < n_be; ++i) {
        host[i] = ggml_backend_buft_is_host(backend_buft[i]);
    }
    auto fits = [&](const std::vector<size_t> & sz) {
        return llama_decode_reserve_fits(sz, host, budget, keep, model.no_alloc() ? SIZE_MAX : gpu_free, fixed);
    };

    std::vector<uint32_t> take;
    std::vector<size_t>   used(n_be, 0);
    std::vector<size_t>   own(n_be, 0);   // 0188: what the taken slots would need with buffers of their own
    std::vector<size_t>   want(n_be, 0);  // 0187f: what the whole ladder needs (the arena of all of them, or their sum)
    if (arena) {
        // one arena for all capacities; if it does not fit, one for the capacities that fit alone
        std::vector<size_t> asize(n_be, 0);
        ggml_gallocr_arena_size(arena.get(), asize.data());
        want = asize;
        std::vector<uint32_t> caps_ok;
        for (const auto & it : need) {
            caps_ok.push_back(it.first);
        }
        if (!fits(asize)) {
            arena.reset(ggml_gallocr_new_n(backend_buft.data(), (int) n_be));
            std::vector<uint32_t> caps_fit;
            for (uint32_t n : caps_ok) {
                if (!fits(need[n])) {
                    continue;
                }
                std::vector<size_t> sizes(n_be, 0);
                if (!lp87_graph(probe.get(), n, mctx.get(), sizes.data())) {
                    caps_fit.clear();
                    break;
                }
                ggml_backend_sched_arena_fit(probe.get(), arena.get());
                caps_fit.push_back(n);
            }
            gf_res_reserve->reset();
            ggml_gallocr_arena_size(arena.get(), asize.data());
            if (!fits(asize)) {
                caps_fit.clear();
            }
            caps_ok = caps_fit;
        }
        for (uint32_t n : ladder) {
            if (std::find(caps_ok.begin(), caps_ok.end(), n) != caps_ok.end()) {
                take.push_back(n);
                for (size_t i = 0; i < n_be; ++i) {
                    own[i] += need[n][i];
                }
            }
        }
        if (!take.empty()) {
            used = asize;
        }
    } else {
        for (uint32_t n : ladder) {
            for (size_t i = 0; i < n_be; ++i) {
                want[i] += need[n][i];
            }
        }
        for (uint32_t n : ladder) {
            std::vector<size_t> tot(n_be, 0);
            for (size_t i = 0; i < n_be; ++i) {
                tot[i] = used[i] + need[n][i];
            }
            if (!fits(tot)) {
                continue;
            }
            used = tot;
            take.push_back(n);
        }
    }
    probe.reset();

    // 0187f: what is not reserved here is built on demand while decoding; the auto-fit counts it (lazy_slots_size)
    lp87_short   = llama_decode_reserve_short(want, used);
    lp87_missing = (int) (ladder.size() - take.size());
    if (lp87_missing > 0 && !model.no_alloc()) {
        // D4: without the auto-fit nothing shrinks the KV for them, so say it at load, loudly; LLAMA_LP0187_STRICT=1 makes
        // the first reservation of a context fail instead (context creation then fails cleanly, before any request)
        const size_t short_mib = llama_decode_reserve_short_max(lp87_short, host) >> 20;
        const std::string msg = format("0187f: %d of %zu decode slots are not reserved (%s); up to %zu MiB per GPU will be "
                "allocated while decoding and can run a GPU out of memory mid-session. Lower ctx-size, use --fit on, or "
                "raise the free memory (LLAMA_LP0187_KEEP_MIB=%zu)", lp87_missing, ladder.size(),
                fixed ? "they do not fit the free memory" : "over LLAMA_LP0187_MIB, LLAMA_LP0187_FIXED=0", short_mib,
                keep >> 20);
        static const bool strict = [] { const char * e = getenv("LLAMA_LP0187_STRICT"); return e && atoi(e) != 0; }();
        if (strict && !lp87_init_done) {
            throw std::runtime_error(msg + " (LLAMA_LP0187_STRICT=1)");
        }
        LLAMA_LOG_WARN("%s: %s\n", __func__, msg.c_str());
    }
    lp87_init_done = true;

    if (model.no_alloc()) {
        lp87_exp_size = used;   // sizing only: the breakdown reports what the slots will take
        return;
    }

    const int64_t t_start_us = ggml_time_us();

    lp87_on = true;
    PASCAL_FIRED("0187");
    PASCAL_FIRED_MODE("fit-decode", "auto");
    lp87_kv = kv_short ? kv_slots : 0;
    if (lp87_kv > 0) {
        LLAMA_LOG_WARN("%s: 0198: decode slots are sized for a KV length of %u of %u\n", __func__, lp87_kv, cparams.n_ctx_seq);
    }

    if (arena && !take.empty()) {
        if (!ggml_gallocr_arena_alloc(arena.get())) {
            LLAMA_LOG_WARN("%s: 0188: allocating the shared decode slot arena failed, no decode slots\n", __func__);
            lp87_short   = want;   // 0187f: every shape is built on demand
            lp87_missing = (int) ladder.size();
            return;
        }
        lp88_arena = std::move(arena);
    }

    std::string caps;
    for (uint32_t n : take) {
        lp85_slot slot;
        slot.sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), n_be,
                sched_params_cur.max_nodes, sched_params_cur.parallel, sched_params_cur.op_offload));
        ggml_backend_sched_set_copy_callback(slot.sched.get(), sched_copy_experts, this);
        ggml_backend_sched_set_realloc_callback(slot.sched.get(), sched_graph_realloc, this);
        slot.gf_res.reset(new llm_graph_result(sched_params_cur.max_nodes));

        if (!lp87_graph(slot.sched.get(), n, mctx.get(), nullptr, lp88_arena.get())) {
            LLAMA_LOG_WARN("%s: 0187: reserving a decode slot for %u tokens failed, %d reserved\n", __func__, n, lp87_n);
            break;
        }
        slot.cap    = n;
        slot.shared = lp88_arena != nullptr;
        slot.rsize.resize(n_be);
        for (size_t i = 0; i < n_be; ++i) {
            slot.rsize[i] = ggml_backend_sched_get_buffer_size(slot.sched.get(), backend_ptrs[i]);
            if (!slot.shared) {
                lp87_exp_size[i] += slot.rsize[i];
            }
        }
        ggml_backend_sched_reset(slot.sched.get());
        lp85_pool.push_back(std::move(slot));
        lp87_n++;
        caps += (caps.empty() ? "" : ",") + std::to_string(n);
    }

    gf_res_reserve->reset();

    size_t arena_dev = 0;   // 0188: the largest device part of the arena
    if (lp88_arena) {
        ggml_gallocr_arena_size(lp88_arena.get(), lp87_exp_size.data());   // counted once, whatever the slot count
        for (size_t i = 0; i < n_be; ++i) {
            if (!ggml_backend_buft_is_host(backend_buft[i])) {
                arena_dev = std::max(arena_dev, lp87_exp_size[i]);
            }
        }
    }

    for (size_t i = 0; i < n_be; ++i) {
        if (lp87_exp_size[i] > 1) {
            if (lp88_arena) {
                LLAMA_LOG_WARN("%s: 0188: %10s shared decode slot arena = %8.2f MiB for %d slots (own buffers would take %.2f MiB)\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), lp87_exp_size[i] / 1024.0 / 1024.0, lp87_n, own[i] / 1024.0 / 1024.0);
            } else {
                LLAMA_LOG_WARN("%s: 0187: %10s decode slots = %8.2f MiB (%.2f MiB per batch token at the full context)\n", __func__,
                        ggml_backend_buft_name(backend_buft[i]), lp87_exp_size[i] / 1024.0 / 1024.0,
                        need[ladder[0]][i] / 1024.0 / 1024.0 / ladder[0]);
            }
        }
    }
    // a warning so that it shows at the default server verbosity, like the 0175 table
    if (lp88_arena) {
        LLAMA_LOG_WARN("%s: 0188: %d of %zu decode slots reserved in one shared arena of %zu MiB per device (batch sizes %s; budget %zu MiB%s, keep %zu MiB, GPU free %zu MiB) in %.2f ms\n",
                __func__, lp87_n, ladder.size(), arena_dev >> 20, caps.empty() ? "-" : caps.c_str(), budget >> 20,
                fixed ? (cparams.decode_slots_fixed ? " not applied: fixed by the auto-fit" : " not applied: fixed") : "", keep >> 20,
                gpu_free == SIZE_MAX ? (size_t) 0 : gpu_free >> 20, (ggml_time_us() - t_start_us) / 1000.0);
    } else {
        LLAMA_LOG_WARN("%s: 0187: %d of %zu decode slots reserved (batch sizes %s; budget %zu MiB%s, keep %zu MiB, GPU free %zu MiB) in %.2f ms\n",
                __func__, lp87_n, ladder.size(), caps.empty() ? "-" : caps.c_str(), budget >> 20,
                fixed ? (cparams.decode_slots_fixed ? " not applied: fixed by the auto-fit" : " not applied: fixed") : "", keep >> 20,
                gpu_free == SIZE_MAX ? (size_t) 0 : gpu_free >> 20, (ggml_time_us() - t_start_us) / 1000.0);
    }
}

void llama_context::lane_switch(int lane) {   // local patch 0090
    if (!lanes || lane == lane_active) {
        return;
    }
    std::swap(sched,              lane_other.sched);
    std::swap(sched_params_cur,   lane_other.params_cur);
    std::swap(gf_res_prev,        lane_other.gf_res_prev);
    std::swap(gf_res_prev_active, lane_other.gf_res_prev_active);
    std::swap(backend_ptrs,       lane_other.backend_ptrs);
    lane_active = lane;
    sched_active = nullptr; // local patch 0185c: a 0085 slot belongs to the lane that built it
    // The meta buffers that both lanes use (weights, KV cache) map the views of a graph to the simple tensors of
    // each device; after the other lane has computed, rebuild and allocate this lane's graph instead of reusing it
    // (as in the PR; our meta plan cache revalidates the containers on reuse anyway).
    gf_res_prev_active = nullptr;
}

void llama_context::sched_reserve_lane() {   // local patch 0090: body of the former sched_reserve()
    LLAMA_LOG_INFO("%s: reserving%s ...\n", __func__, lanes ? (lane_active ? " lane 1" : " lane 0") : "");

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    // local patch 0175: an adaptive ubatch reserves n_ubatch_res, the larger ubatches must fit in the same buffers
    const uint32_t n_tokens = cparams.n_ubatch_res < cparams.n_ubatch ? std::min(cparams.n_ctx, cparams.n_ubatch_res) :
        std::min(cparams.n_ctx, llama_ub_for_kv(cparams.n_ubatch, cparams.n_ctx, llama_ub_kv_budget(model, cparams)));

    const size_t max_nodes = this->graph_max_nodes();

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    gf_res_prev_active = nullptr;

    gf_res_reserve->set_max_nodes(max_nodes);
    gf_res_reserve->reset();
    for (auto & res : gf_res_prev) {
        res->set_max_nodes(max_nodes);
        res->reset();
    }

    // with the MoE cache only the first reserve creates the scheduler (no pipeline parallelism), the later ones reuse it
    const bool sched_created = !sched;

    sched_new({
        /*.max_nodes  =*/ max_nodes,
        /*.parallel   =*/ cparams.pipeline_parallel,
        /*.op_offload =*/ cparams.op_offload,
    });

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    // the fused-op probes use F32 activations, the activation type is resolved after them
    // a fused op without a BF16 version on its device makes the whole context use F32, the op is not unfused
    cparams.act_type = GGML_TYPE_F32;

    // auto flash attention is resolved only in the first reserve, before anything is stored in the memory
    const bool fa_auto_disabled = resolve_fused_ops(mctx.get(), n_seqs);

    // the memory was created before auto flash attention was resolved, with V laid out for flash attention;
    // without it that layout costs a full V transpose per layer and token, so recreate the (still empty) memory
    if (fa_auto_disabled && memory) {
        LLAMA_LOG_INFO("%s: flash attention disabled, recreating the memory with transposed V\n", __func__);
        mctx.reset();
        memory.reset();
        memory.reset(model.create_memory(params_mem, cparams));
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // only the recreate above uses the memory parameters
    params_mem.mem_other = nullptr;

    resolve_act_type(mctx.get(), n_seqs);

    // the MoE cache borrows the part of the compute buffer that only the large ubatches use
    // only the main decoder uses the borrowed layers
    // without allocations nothing is borrowed, the cache only tells what it would borrow (see llama_get_moe_cache_borrow_size)
    std::vector<std::pair<ggml_backend_t, size_t>> borrow_need;
    if (sched_created && !sched_child && moe_cache && memory && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training) {
        borrow_need = moe_cache_borrow_reserve(mctx.get());
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // --kv-unified on an indexer model: first the full ubatch at one sequence's share of the pool, so that the buffers
    // are at least what the per-sequence cache reserved (the reserves below only grow them)
    std::vector<size_t> kvu_floor_size;
    if (cparams.n_kvu_floor > 0 && model.no_alloc()) {
        kvu_floor_size.assign(backend_ptrs.size(), 0);
    }
    if (!kvu_floor_reserve(model.no_alloc(), kvu_floor_size.empty() ? nullptr : kvu_floor_size.data())) {
        kvu_floor_size.clear();
    }

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve_prompt(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        for (size_t i = 0; i < kvu_floor_size.size() && i < backend_buf_exp_size.size(); ++i) {
            backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], kvu_floor_size[i]);
        }
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new({
                    /*.max_nodes  =*/ max_nodes,
                    /*.parallel   =*/ false,
                    /*.op_offload =*/ cparams.op_offload,
                });
                kvu_floor_reserve(false, nullptr);
                gf = graph_reserve_prompt(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // the margin covers the small graphs that need more than the measured one, and the alignment and padding of the banks
    for (const auto & [backend, need] : borrow_need) {
        const size_t ib     = std::find(backend_ptrs.begin(), backend_ptrs.end(), backend) - backend_ptrs.begin();
        const size_t have   = model.no_alloc() ? backend_buf_exp_size[ib] : ggml_backend_sched_get_buffer_size(sched.get(), backend);
        const size_t margin = need/4;
        LLAMA_LOG_INFO("%s: %s compute buffer = %.2f MiB, the small ubatches need %.2f MiB + %.2f MiB margin\n", __func__,
                ggml_backend_name(backend), have/1024.0/1024.0, need/1024.0/1024.0, margin/1024.0/1024.0);
        moe_cache->borrow(backend, have > need + margin ? have - need - margin : 0, model.no_alloc());
    }

    // fill the MoE cache after borrowing, before the first graph; no_alloc probes skip it
    if (sched_created && !sched_child && moe_cache && memory &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !cparams.training && !model.no_alloc()) {
        moe_cache->warmup();
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;

        // local patch 0236: a speculative decode step has the token and up to n_rs_seq drafts per sequence
        const uint32_t n_tokens_draft = std::min(n_seqs*(1 + cparams.n_rs_seq), n_tokens);
        if (n_tokens_draft > n_seqs && PASCAL_ON("0236", true)) {
            // not fatal: without it the first draft step is planned when it comes, the pp reserve below allocates the buffers again
            if (!graph_reserve(n_tokens_draft, n_seqs, std::min(n_tokens_draft, cparams.n_outputs_max), mctx.get(), model.no_alloc())) {
                LLAMA_LOG_WARN("%s: the draft step of %u tokens was not reserved\n", __func__, n_tokens_draft);
            }
        }
        cache_only_reserve(n_tokens, n_seqs, mctx.get());
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve_prompt(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    if (lane_active == 0) {
        ub_table_build();   // local patch 0175
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));
}

// 0236: a prompt ubatch without outputs ends at the last cache update (cache_only in the model), a graph of its own size.
// Without a plan of its own it grows with the pools while the prompt is read. Call it before the reserve of the full graph.
// shortcut: glm5-next only, qwen4exp builds the same graph: measure it there before adding it
void llama_context::cache_only_reserve(uint32_t n_tokens, uint32_t n_seqs, const llama_memory_context_i * mctx) {
    if (model.arch != LLM_ARCH_GLM5_NEXT || !PASCAL_ON("0236", true)) {
        return;
    }
    if (!graph_reserve(n_tokens, n_seqs, 0, mctx, model.no_alloc())) {
        LLAMA_LOG_WARN("%s: the prompt graph without outputs was not reserved\n", __func__);
    }
}

// --kv-unified on an indexer model (n_kvu_floor > 0): reserve the per-sequence cache's reserve ubatch (n_ubatch_kvu) at
// one sequence's share of the pool, so that
// the compute buffers are at least what the per-sequence cache reserved; reserves of smaller graphs after it keep them.
// false = nothing reserved (off, or it did not fit)
bool llama_context::kvu_floor_reserve(bool split_only, size_t * sizes) {
    if (cparams.n_kvu_floor == 0 || !memory || cparams.n_kvu_floor >= cparams.n_ctx) {
        return false;
    }
    llama_memory_reserve_cap_set(cparams.n_kvu_floor);
    llama_memory_context_ptr mctx = memory->init_full();
    llama_memory_reserve_cap_set(0);
    if (!mctx) {
        return false;
    }
    const uint32_t ub = std::min(cparams.n_ubatch_kvu, cparams.n_kvu_floor);
    if (!graph_reserve_prompt(ub, cparams.n_seq_max, std::min(ub, cparams.n_outputs_max), mctx.get(), split_only, sizes)) {
        LLAMA_LOG_WARN("%s: --kv-unified: the ubatch %u at KV %u did not fit, buffers sized for the reserve ubatch only\n",
                __func__, ub, cparams.n_kvu_floor);
        return false;
    }
    return true;
}
