// Adaptive ubatch (local patch 0175 + UB-KV-BUDGET + UB-SPEED-TABLE), Alex_C.T Pascal fork, D5 category "ubatch".
// Moved verbatim from src/llama-context.cpp; see docs/backend/pascal/ubatch.md.
#include "ggml-pascal-modes.h"
#include "llama-ubatch.h"

#include "../../llama-context.h"
#include "../../llama-impl.h"
#include "../../llama-model.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

// LLAMA_UB_KV_BUDGET=N: halve n_ubatch (down to 64) until n_ubatch * n_kv <= N, so the indexer and attention buffers
// that grow with n_ubatch * n_kv fit at long context while short prompts keep the full ubatch.
// Applies only to models with a sparse-attention indexer and to n_ctx >= LLAMA_UB_KV_MIN_CTX. Unset or 0 = off.
uint64_t llama_ub_kv_budget(const llama_model & model, const llama_cparams & cparams) {
    static const uint64_t budget = [] {
        const char * e = getenv("LLAMA_UB_KV_BUDGET");
        return e ? (uint64_t) strtoull(e, nullptr, 10) : (uint64_t) 0;
    }();
    static const uint64_t min_ctx = [] {
        const char * e = getenv("LLAMA_UB_KV_MIN_CTX");
        return e ? (uint64_t) strtoull(e, nullptr, 10) : (uint64_t) 0;
    }();
    if (budget == 0 || model.hparams.indexer_top_k == 0 || cparams.n_ctx < min_ctx) {
        return 0;
    }
    return budget;
}

uint32_t llama_ub_for_kv(uint32_t n_ubatch, uint64_t n_kv, uint64_t budget) {
    if (budget == 0 || n_kv == 0) {
        return n_ubatch;
    }
    uint32_t ub = n_ubatch;
    while (ub > 64 && (uint64_t) ub * n_kv > budget) {
        ub /= 2;
    }
    return ub;
}

// LLAMA_UB_SPEED_TABLE=<file>: the ubatch that measured fastest per model, GPU set and KV length. Lines
// "<model>|<gpu> <kv_upto|any> <ubatch>"; <model> is the GGUF general.name (or the model file's name) with spaces as _,
// <gpu> is '+'-joined name parts (spaces as _), one per GPU in device order; either part may be *, and * alone matches
// anything. The first matching key in the file wins, its rows are taken by the smallest kv_upto >= the batch's KV end.
// No matching key: no cap (the ubatch picked by the memory fit, as without a table).
// tests/pascal/ubatch/ub_calibrate.py writes one. The ubatch used is the smaller of this and the one picked otherwise.
std::vector<llama_ub_speed_row> llama_ub_speed_load(const llama_model & model) {
    std::vector<llama_ub_speed_row> rows;
    const char * path = getenv("LLAMA_UB_SPEED_TABLE");
    if (!path || !*path || !ggml_pascal_mode_on(ggml_pascal_ubatch_mode()) || !PASCAL_ON("UB-SPEED-TABLE", true)) {
        return rows;
    }
    PASCAL_FIRED("UB-SPEED-TABLE");
    FILE * f = fopen(path, "r");
    if (!f) {
        LLAMA_LOG_WARN("%s: cannot open LLAMA_UB_SPEED_TABLE %s, ignored\n", __func__, path);
        return rows;
    }
    std::vector<std::string> devices;
    std::string gpus;
    auto append_gpu = [&](ggml_backend_dev_t dev) {
        const auto type = ggml_backend_dev_type(dev);
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            std::string d = ggml_backend_dev_description(dev);
            std::replace(d.begin(), d.end(), ' ', '_');
            if (!devices.empty()) {
                gpus += "+";
            }
            gpus += d;
            devices.push_back(d);
        }
    };
    for (const auto & device : model.devices) {
        if (device.is_meta) {
            for (auto * dev : model.get_split_state_ud.split_devices) {
                append_gpu(dev);
            }
        } else {
            append_gpu(device.dev);
        }
    }
    const std::string mkey = llama_ub_profile_model(model.name, model.file_name);
    std::string chosen;
    bool old_format = false;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        char key[256];
        char kv[64];
        unsigned ub = 0;
        if (line[0] == '#' || sscanf(line, "%255s %63s %u", key, kv, &ub) != 3 || ub == 0) {
            continue;
        }
        old_format |= strcmp(key, "*") != 0 && strchr(key, '|') == nullptr;
        if (chosen.empty() && llama_ub_profile_matches(key, mkey, devices)) {
            chosen = key;
        }
        if (chosen.empty() || chosen != key) {
            continue;
        }
        const uint64_t upto = strcmp(kv, "any") == 0 ? UINT64_MAX : (uint64_t) strtoull(kv, nullptr, 10);
        rows.push_back({ upto, ub });
    }
    fclose(f);
    std::sort(rows.begin(), rows.end(), [](const llama_ub_speed_row & x, const llama_ub_speed_row & y) {
        return x.kv_upto < y.kv_upto;
    });
    if (chosen.empty() && old_format) {
        LLAMA_LOG_WARN("%s: LLAMA_UB_SPEED_TABLE %s has keys without a model ('<gpu>' instead of '<model>|<gpu>'); they are "
                "ignored, rerun tests/pascal/ubatch/ub_calibrate.py for this model\n", __func__, path);
    }
    LLAMA_LOG_INFO("%s: LLAMA_UB_SPEED_TABLE: %zu rows for '%s' (model: %s, GPUs: %s)\n", __func__, rows.size(),
            chosen.empty() ? "no match" : chosen.c_str(), mkey.c_str(), gpus.c_str());
    if (!rows.empty()) {
        PASCAL_FIRED_MODE("ubatch-policy", "auto");
    }
    return rows;
}

// LLAMA_UB_KV_LOG: log ubatch changes picked by the KV budget and by 0175
bool llama_ub_kv_log() {
    static const bool on = getenv("LLAMA_UB_KV_LOG") != nullptr;
    return on;
}

// local patch 0175 (adaptive ubatch). The compute buffers are reserved for n_ubatch_res tokens at the full context. A
// larger ubatch can run in the same buffers as long as the KV length (n_kv) its graph sees is short enough; this measures
// that length for each candidate ubatch on the real graph (graph_reserve into sizes only, nothing is allocated), with
// the full-cache memory context capped at a KV length (llama_memory_reserve_cap_set). Any model and memory type works:
// a memory type that ignores the cap measures its full size, so it only gets ubatches that fit at the full context.
// decode() asks the memory context for an upper bound of n_kv over the batch's ubatches before using a larger ubatch.
void llama_context::ub_table_build() {
    ub_table.clear();
    ub_table1.clear();
    ub_ref_size.clear();
    ub_n_outputs = 0;

    const uint32_t res = cparams.n_ubatch_res;
    if (res >= cparams.n_ubatch || !memory || model.no_alloc() || cparams.n_ctx <= res || cparams.training) {
        return;
    }
    static const bool off = [] { const char * e = getenv("LLAMA_UB_ADAPT"); return !PASCAL_ON("0175", !(e != nullptr && atoi(e) == 0)); }();
    if (off || !ggml_pascal_mode_on(ggml_pascal_ubatch_mode())) {
        LLAMA_LOG_INFO("%s: adaptive ubatch disabled (LLAMA_UB_ADAPT=0), ubatch %u\n", __func__, res);
        return;
    }
    PASCAL_FIRED("0175");

    const int64_t t0 = ggml_time_us();

    const size_t nb = backend_ptrs.size();
    ub_ref_size.resize(nb);
    for (size_t i = 0; i < nb; ++i) {
        ub_ref_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
    }

    const uint32_t n_seqs = cparams.n_seq_max;
    // prompt batches output a token per sequence; batches with more outputs keep n_ubatch_res
    ub_n_outputs = std::min(n_seqs, cparams.n_outputs_max);

    std::vector<size_t> sz(nb);
    int n_meas = 0;
    // n_seq_meas sequences in the measured ubatch; stream_cap > 0: the full-cache contexts present that many streams
    auto fits = [&](uint32_t ub, uint32_t cap, uint32_t n_seq_meas, uint32_t stream_cap) -> bool {
        llama_memory_reserve_cap_set(cap);
        llama_memory_reserve_streams_set(stream_cap);
        llama_memory_context_ptr mctx = memory->init_full();
        llama_memory_reserve_cap_set(0);
        llama_memory_reserve_streams_set(0);
        if (!mctx) {
            return false;
        }
        std::fill(sz.begin(), sz.end(), 0);
        ++n_meas;
        if (!graph_reserve_prompt(ub, n_seq_meas, std::max(1u, std::min(ub, std::min(n_seq_meas, ub_n_outputs))), mctx.get(), true, sz.data())) {
            return false;
        }
        for (size_t i = 0; i < nb; ++i) {
            if (sz[i] > ub_ref_size[i]) {
                return false;
            }
        }
        return true;
    };

    // KV lengths are searched in steps of 256 cells (the n_kv padding), at most ~8 steps per ubatch
    const uint32_t n_pad = 256;
    const uint32_t kv_max = GGML_PAD(cparams.n_ctx, n_pad);
    const uint32_t step = std::max(n_pad, GGML_PAD(kv_max/64, n_pad));

    // candidates in steps of res/2 (at least 64) up to n_ubatch; the KV limit only shrinks as the ubatch grows, so each
    // search starts below the smallest length the previous candidate did not fit (0175b)
    const auto cands = llama_ub_candidates(res, cparams.n_ubatch, ub_speed_rows);

    auto build = [&](std::vector<std::pair<uint32_t, uint32_t>> & table, uint32_t n_seq_meas, uint32_t stream_cap) {
        std::string desc;
        uint32_t hi_known = UINT32_MAX; // smallest KV length a smaller candidate did not fit
        for (const uint32_t ub : cands) {
            uint32_t lim;
            const uint32_t lo0 = std::max(n_pad, GGML_PAD(ub, n_pad));
            if (hi_known == UINT32_MAX && fits(ub, kv_max, n_seq_meas, stream_cap)) {
                lim = UINT32_MAX;
            } else if (hi_known <= lo0 || !fits(ub, lo0, n_seq_meas, stream_cap)) {
                break;   // not even its own tokens fit, larger ubatches fit less
            } else {
                uint32_t lo = lo0;                                // fits
                uint32_t hi = std::min(kv_max, hi_known);         // does not fit
                while (hi - lo > step) {
                    const uint32_t mid = GGML_PAD((lo + hi)/2, n_pad);
                    if (mid >= hi) {
                        break;
                    }
                    if (fits(ub, mid, n_seq_meas, stream_cap)) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                lim = lo;
                hi_known = hi;
            }
            table.emplace_back(ub, lim);
            desc += format(" %u@%s", ub, lim == UINT32_MAX ? "any" : format("%u", lim).c_str());
        }
        return desc;
    };

    std::string desc;
    std::string desc1;
    // Fit probes can leave a different capacity from the final reserved
    // graph (0175d). Re-measure once against the settled sizes. A second
    // change invalidates both tables, even if only a single stream fit.
    for (int attempt = 0; attempt < 2; ++attempt) {
        desc = build(ub_table, n_seqs, 0);
        if (!cparams.kv_unified && n_seqs > 1) {
            desc1 = build(ub_table1, 1, 1);
        }

        // Oversize probes may free the buffers. Restore the floor first.
        kvu_floor_reserve(false, nullptr);
        llama_memory_context_ptr mctx = memory->init_full();
        const uint32_t tokens = std::min(cparams.n_ctx, res);
        if (!mctx || !graph_reserve_prompt(tokens, n_seqs, std::min(tokens, cparams.n_outputs_max), mctx.get())) {
            LLAMA_LOG_WARN("%s: could not restore the reserved graph, adaptive ubatch off\n", __func__);
            ub_table.clear();
            ub_table1.clear();
            break;
        }

        for (size_t i = 0; i < nb; ++i) {
            sz[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
        }
        if (sz == ub_ref_size) {
            break;
        }
        ub_table.clear();
        ub_table1.clear();
        ub_ref_size = sz;
        LLAMA_LOG_WARN("%s: compute buffers changed during measurement, %s\n", __func__,
                attempt == 0 ? "rebuilding adaptive ubatch tables" : "adaptive ubatch off");
    }

    if (!ub_table.empty() || !ub_table1.empty()) {
        PASCAL_FIRED_MODE("ubatch-policy", "auto");
    }
    LLAMA_LOG_WARN("%s: adaptive ubatch (0175): reserve %u at n_ctx %u, ubatch@max-n_kv:%s%s%s (%d graphs, %.1f ms)\n",
            __func__, res, cparams.n_ctx, ub_table.empty() ? " none" : desc.c_str(),
            ub_table1.empty() ? "" : "; one sequence:", ub_table1.empty() ? "" : desc1.c_str(), n_meas, (ggml_time_us() - t0)/1000.0);
}
