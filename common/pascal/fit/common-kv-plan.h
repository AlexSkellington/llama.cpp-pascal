// 0112 / 0113 / 0167 / 0187f: measured KV capacity planning.
// Alex_C.T Pascal fork, D5 category "fit" (0202 bisection of the verified size, 0203 plan cache: 12-21). Fragment of common/common.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fit.md.
// local patch 0167: a separate draft model loaded by the kv-plan, taken over by common_speculative_init_result
static struct {
    llama_model *    model = nullptr;
    std::string      path;
    llama_split_mode split_mode = LLAMA_SPLIT_MODE_NONE;
} g_lp167;

llama_model * common_lp167_take_draft(const std::string & path, llama_split_mode split_mode) {
    if (g_lp167.model == nullptr || g_lp167.path != path || g_lp167.split_mode != split_mode) {
        return nullptr;
    }
    llama_model * m = g_lp167.model;
    g_lp167.model = nullptr;
    return m;
}

// local patch 0203 (Alex_C.T, 2026-12-21): kv-plan result cache, for fast model switches. The plan builds probe
// contexts (KV, compute buffers, decode slots, MTP context) to measure memory, 5-20 s a load on 2x P5000. Its result
// depends only on the model files, the memory-relevant settings, the runtime, the devices and the free memory, so it is
// stored under a key made of all of those and reused while every GPU has at least as much free memory as when it was
// measured. Log: "kv-plan cache: HIT / MISS / STALE / off". LLAMA_KV_PLAN_CACHE=0 turns it off.
// 0213: stored next to the model (LLAMA_KV_PLAN_CACHE_DIR, or <llama.cpp cache dir>/kv-plan when that folder is
// read-only) and used without a probe. If the last such start never became ready, or with LLAMA_KV_PLAN_CACHE_VERIFY=1,
// one probe at the stored size runs first; if the context cannot be created, the entry is dropped and planned again.
// 0203: with clearly more free memory than when it was measured, the entry is planned again too.
#include "build-info.h"
#include <set>
#if !defined(_WIN32)
#include <dlfcn.h>
#include <unistd.h>
extern char ** environ;
#endif

static bool kvp_cache_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_KV_PLAN_CACHE"); return PASCAL_ON("0203", !e || atoi(e) != 0); }();
    return on;
}

static std::filesystem::path kvp_cache_dir() {
    const char * e = getenv("LLAMA_KV_PLAN_CACHE_DIR");
    return e && *e ? std::filesystem::path(e) : fs_get_cache_directory() / "kv-plan";
}

static std::string kvp_file_sig(const std::string & path) {
    if (path.empty()) {
        return "-";
    }
    std::error_code ec;
    const auto sz = std::filesystem::file_size(path, ec);
    const auto mt = std::filesystem::last_write_time(path, ec);
    return path + "#" + std::to_string(ec ? 0 : sz) + "#" + std::to_string(ec ? 0 : (long long) mt.time_since_epoch().count());
}

// the runtime: the executable and every loaded llama / ggml / backend library (size + mtime), so any rebuild is a new
// key even when the build carries no commit id
static std::string kvp_runtime_sig() {
    std::set<std::string> files;
#if !defined(_WIN32)
    Dl_info di;
    if (dladdr((void *) &llama_model_n_params, &di) && di.dli_fname) { files.insert(di.dli_fname); }
    if (dladdr((void *) &ggml_backend_dev_count, &di) && di.dli_fname) { files.insert(di.dli_fname); }
    for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
        if (dladdr((void *) ggml_backend_reg_get(i), &di) && di.dli_fname) { files.insert(di.dli_fname); }
    }
#endif
#if defined(__linux__)
    char exe[4096] = {0};
    const ssize_t n_exe = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n_exe > 0) {
        exe[n_exe] = 0;
        files.insert(exe);
    }
#endif
    std::string s = llama_build_info();
    for (const auto & f : files) {
        s += " " + kvp_file_sig(f);
    }
    return s;
}


// everything the probes depend on except the free memory (checked separately)
static std::string kvp_cache_key(const common_params & params, const llama_model * model, const llama_context_params & cp,
        const std::vector<ggml_backend_dev_t> & devs, const std::vector<int64_t> & total) {
    std::string k;
    auto add = [&](const std::string & name, const std::string & v) { k += name; k += '='; k += v; k += '\n'; };
    add("runtime", kvp_runtime_sig());
    add("planner", std::string("0205 depth ") + (getenv("LLAMA_KV_PLAN_DEPTH") ? getenv("LLAMA_KV_PLAN_DEPTH") : "1"));
    {
        std::ifstream f("/proc/driver/nvidia/version");   // the driver decides what a CUDA context itself takes
        std::string line;
        std::getline(f, line);
        add("driver", line);
    }
    add("model", kvp_file_sig(params.model.path));
    add("mmproj", kvp_file_sig(params.mmproj.path));
    add("draft", kvp_file_sig(params.speculative.draft.mparams.path));
    add("n_params", std::to_string(llama_model_n_params(model)));
    add("ctx", std::to_string(cp.n_seq_max) + " " + std::to_string(cp.n_batch) + " " + std::to_string(cp.n_ubatch) + " " +
        std::to_string((int) cp.type_k) + " " + std::to_string((int) cp.type_v) + " " + std::to_string((int) cp.flash_attn_type) + " " +
        std::to_string(cp.offload_kqv) + " " + std::to_string(cp.kv_unified) + " " + std::to_string(cp.swa_full) + " " +
        std::to_string(cp.n_outputs_max) + " " + std::to_string((int) cp.ctx_type) + " " + std::to_string(cp.embeddings));
    add("pool", std::to_string(params.kv_pool_sched) + " " + std::to_string(params.fit_params_util) + " " +
        std::to_string(params.fit_params_lazy) + " " + std::to_string(params.n_parallel));
    std::string tg;
    for (size_t i = 0; i < params.fit_params_target.size(); ++i) {
        tg += std::to_string(params.fit_params_target[i]) + ",";
    }
    add("margins", tg);
    std::string sp;
    for (const auto t : params.speculative.types) {
        sp += std::to_string((int) t) + ",";
    }
    add("spec", sp + " " + std::to_string(params.speculative.draft.n_max) + " " + std::to_string(params.speculative.draft.n_ubatch) +
        " " + std::to_string((int) params.speculative.draft.cache_type_k) + " " + std::to_string((int) params.speculative.draft.cache_type_v) +
        " " + std::to_string(params.speculative.draft.kv_window));
    std::string ts;
    for (size_t i = 0; i < llama_max_devices(); ++i) {
        ts += std::to_string(params.tensor_split[i]) + ",";
    }
    add("split", std::to_string((int) params.split_mode) + " " + std::to_string(params.main_gpu) + " " +
        std::to_string(params.n_gpu_layers) + " " + ts);
    // a buffer override is its pattern AND where it sends the tensors ("exps=CPU" and "exps=CUDA1" place them differently)
    auto overrides_sig = [](const std::vector<llama_model_tensor_buft_override> & ovs) {
        std::string s;
        for (const auto & o : ovs) {
            if (o.pattern) {
                s += std::string(o.pattern) + "=" + (o.buft ? ggml_backend_buft_name(o.buft) : "?") + ";";
            }
        }
        return s;
    };
    add("overrides", overrides_sig(params.tensor_buft_overrides));
    // more context settings the probes build with: each changes a compute buffer, a cache or a reserve size
    add("ctx2", std::to_string(cp.n_ubatch_reserve) + " " + std::to_string(cp.n_rs_seq) + " " +
        std::to_string(cp.n_outputs_max_per_seq) + " " + std::to_string((int) cp.pooling_type) + " " +
        std::to_string((int) cp.attention_type) + " " + std::to_string(cp.op_offload) + " " +
        std::to_string(cp.split_overlap) + " " + std::to_string(cp.moe_cache_size) + " " + std::to_string(cp.moe_cache_cpu_share));
    // --override-kv changes the model's hyperparameters after the file is read (expert count, head counts, SWA ...)
    std::string kvo;
    for (const auto & o : params.kv_overrides) {
        if (o.key[0] == 0) {
            continue;   // the list ends with an empty key
        }
        kvo += std::string(o.key) + ":" + std::to_string((int) o.tag) + "=";
        switch (o.tag) {
            case LLAMA_KV_OVERRIDE_TYPE_INT:   kvo += std::to_string(o.val_i64); break;
            case LLAMA_KV_OVERRIDE_TYPE_FLOAT: kvo += std::to_string(o.val_f64); break;
            case LLAMA_KV_OVERRIDE_TYPE_BOOL:  kvo += o.val_bool ? "1" : "0"; break;
            case LLAMA_KV_OVERRIDE_TYPE_STR:   kvo += std::string(o.val_str, strnlen(o.val_str, sizeof(o.val_str))); break;
        }
        kvo += ";";
    }
    add("kv_overrides", kvo);
    // a separate draft model: where its weights go (its own devices, layers and overrides; see common_base_params_to_speculative)
    std::string dd;
    for (const auto d : params.speculative.draft.devices) {
        if (d != nullptr) {
            dd += std::string(ggml_backend_dev_name(d)) + ",";
        }
    }
    add("draft_place", dd + " " + std::to_string(params.speculative.draft.n_gpu_layers) + " " +
        overrides_sig(params.speculative.draft.tensor_buft_overrides));
    for (size_t j = 0; j < devs.size(); ++j) {
        add("dev" + std::to_string(j), std::string(ggml_backend_dev_description(devs[j])) + " " + std::to_string(total[j]));
    }
    std::vector<std::string> envs;   // every fork switch (LLAMA_* / GGML_*) can change a buffer size
#if defined(_WIN32)
    char ** env_list = _environ;
#else
    char ** env_list = environ;
#endif
    // switches that change no buffer: a new value must not cost a new plan (11 to 45 s)
    static const char * const no_buffer[] = { "LLAMA_DIRECT_LOAD", "LLAMA_LOAD_HASH", "LLAMA_PASCAL_REPORT", "LLAMA_SPEC_N_ADAPT", "GGML_META_LP170_SPIN_US" };
    for (char ** e = env_list; e && *e; ++e) {
        if (std::any_of(std::begin(no_buffer), std::end(no_buffer), [&](const char * n) { return strncmp(*e, n, strlen(n)) == 0; })) {
            continue;
        }
        if ((strncmp(*e, "LLAMA_", 6) == 0 || strncmp(*e, "GGML_", 5) == 0) && strncmp(*e, "LLAMA_KV_PLAN_CACHE", 19) != 0 &&
                strncmp(*e, "LLAMA_LOG", 9) != 0 && strstr(*e, "API_KEY") == nullptr) {   // never write a secret next to the model
            envs.emplace_back(*e);
        }
    }
    std::sort(envs.begin(), envs.end());
    for (const auto & e : envs) {
        add("env", e);
    }
    return k;
}

static std::string kvp_cache_hash(const std::string & key) {
    uint64_t h = 1469598103934665603ULL;   // FNV-1a 64
    for (unsigned char c : key) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char buf[17];
    snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) h);
    return buf;
}

#include "common-kv-plan-file.h"

// the entry this start uses, until common_kv_plan_started()
static std::filesystem::path g_kvp_file;
static bool g_kvp_trusted = false;   // used without a probe

void common_kv_plan_started() {
    if (!g_kvp_file.empty()) {
        kvp_entry_started(g_kvp_file);
        g_kvp_file.clear();
    }
}

static bool common_kv_plan_active(const common_params & params, const llama_model_params & mparams, const llama_context_params & cparams) {
    return cparams.n_ctx == 0 && params.fit_params && (mparams.split_mode == LLAMA_SPLIT_MODE_TENSOR || params.fit_params_util > 0.0f);
}

static void common_kv_plan(common_params & params, llama_model * model, llama_context_params & cparams, uint64_t * capacity = nullptr) {
    constexpr int64_t MiB = 1024*1024;
    const int64_t t_plan_us = ggml_time_us();   // local patch 0203
    // the GPUs that hold the model: --device if given, else every GPU
    std::vector<ggml_backend_dev_t> devs;
    std::vector<size_t>             dev_idx;   // index in the ggml device list (the --fit-target index)
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        bool use = params.devices.empty();
        for (ggml_backend_dev_t pd : params.devices) {
            use = use || pd == d;
        }
        if (use) {
            devs.push_back(d);
            dev_idx.push_back(i);
        }
    }
    if (devs.empty()) {
        LOG_WRN("kv-plan: no GPU devices, keeping the default context size%s", "\n");
        return;
    }
    const size_t nd = devs.size();
    const uint32_t n_streams = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
    const uint32_t align     = 256 * n_streams;
    const uint32_t n_train   = llama_model_n_ctx_train(model);
    // --kv-pool-sched: the one unified pool may hold more than one trained context, every slot still stops at n_train
    const uint64_t n_cap     = uint64_t(n_train) *
        ((cparams.kv_unified && params.kv_pool_sched) ? std::max<uint32_t>(1, cparams.n_seq_max) : n_streams);

    // the MTP context follows the target context and runs on the same weights (common_fit_apply builds it the same way)
    const bool spec_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(),
        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    common_params        params_dft  = common_base_params_to_speculative(params);
    llama_context_params cparams_dft = common_context_params_to_llama(params_dft);
    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    cparams_dft.n_rs_seq = 0;
    // local patch 0167: a separate draft model is loaded here, the way the server loads it (split like the target under
    // 0160), before the free memory is read, and its context is part of every probe; the server then takes it over
    static const bool lp167 = [] { const char * e = getenv("LLAMA_LP167"); return PASCAL_ON("0167", !e || atoi(e) != 0); }();
    llama_model *        model_sep = nullptr;
    llama_context_params cparams_sep = common_context_params_to_llama(params_dft);
    if (spec_mtp) {
        cparams_sep.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }
    cparams_sep.n_rs_seq = 0;
    if (params.speculative.has_dft()) {
        const std::string & path_dft = params.speculative.draft.mparams.path;
        if (!lp167) {
            LOG_WRN("kv-plan: a separate draft model is not part of the probes; keep its memory in --fit-target%s", "\n");
        } else if (g_lp167.model != nullptr && g_lp167.path == path_dft && g_lp167.split_mode == params_dft.split_mode) {
            model_sep = g_lp167.model; // a second plan (0113 slots) reuses the loaded draft
        } else {
            if (g_lp167.model != nullptr) {
                llama_model_free(g_lp167.model);
                g_lp167.model = nullptr;
            }
            llama_model_params mparams_sep = common_model_params_to_llama(params_dft);
            PASCAL_FIRED("0167");
            model_sep = common_model_load(params.speculative.draft.mparams.get_paths(), mparams_sep);
            if (model_sep != nullptr) {
                g_lp167.model      = model_sep;
                g_lp167.path       = path_dft;
                g_lp167.split_mode = params_dft.split_mode;
                LOG_INF("kv-plan: separate draft model '%s' loaded for the probes (%s), its weights and context are counted%s",
                    path_dft.c_str(), params_dft.split_mode == LLAMA_SPLIT_MODE_TENSOR ? "split like the target" : "one device", "\n");
            } else {
                LOG_WRN("kv-plan: the separate draft model did not load for the probes; keep its memory in --fit-target%s", "\n");
            }
        }
    }

    std::vector<int64_t> lazy_last;   // --fit-lazy: per GPU, the on-demand compute buffers counted at the last probe
    int32_t              lazy_shapes = 0;
    auto read_free = [&](std::vector<int64_t> & fr, std::vector<int64_t> * tot) {
        fr.assign(nd, 0);
        if (tot) {
            tot->assign(nd, 0);
        }
        for (size_t j = 0; j < nd; ++j) {
            size_t f = 0, t = 0;
            ggml_backend_dev_memory(devs[j], &f, &t);
            fr[j] = int64_t(f);
            if (tot) {
                (*tot)[j] = int64_t(t);
            }
        }
    };
    // local patch 0205 (Alex_C.T, 2026-12-21): kernels take scratch from the CUDA pool while they run (the indexer and
    // attention at the adaptive ubatch's deep operating point), sized by ubatch x KV length; no graph reserve sees it.
    // Qwen4 with the shared pool used ~1.5 GiB per GPU after load during a deep prompt with a 4K image at 643072 cells.
    // The 16384-cell probe runs that operating ubatch at two KV lengths and the line through the two readings, at
    // each larger probe's full KV length, counts as used: a batch in a shared pool runs over every chat's cells.
    // LLAMA_KV_PLAN_DEPTH=0 turns it off.
    static const bool depth_on = [] { const char * e = getenv("LLAMA_KV_PLAN_DEPTH"); return PASCAL_ON("0205", !e || atoi(e) != 0); }();
    bool depth_applies = false;   // set by the first probe: an indexer model under --kv-unified
    std::vector<int64_t> scr_a, scr_b;
    uint32_t scr_ka = 0, scr_kb = 0, scr_n = 0;   // the two KV lengths measured, in the context of scr_n cells
    auto scratch_at = [&](uint32_t kv, size_t j) -> int64_t {
        const double per = scr_kb > scr_ka ? std::max(0.0, double(scr_b[j] - scr_a[j]) / double(scr_kb - scr_ka)) : 0.0;
        return std::max<int64_t>(scr_b[j], int64_t(double(scr_b[j]) + per * (double(kv) - double(scr_kb))));
    };
    // create the contexts at n_ctx, read every GPU's free memory, free them; false if creation failed
    auto probe = [&](uint32_t n_ctx, std::vector<int64_t> & fr) -> bool {
        llama_context_params cp = cparams;
        cp.n_ctx      = n_ctx;
        cp.samplers   = nullptr;
        cp.n_samplers = 0;
        cp.decode_slots_fixed = true;   // local patch 0187f: every probe reserves the decode slots the chosen size will
        llama_context * ctx = llama_init_from_model(model, cp);
        if (ctx == nullptr) {
            return false;
        }
        // 0206: a first guess can be so large that the target context alone is over the margin. The draft context would run
        // out of memory in the backend's own buffers then, which ends the process, so report what is left and let the search shrink
        if ((spec_mtp || model_sep != nullptr) && PASCAL_ON("0206", true)) {
            read_free(fr, nullptr);
            bool over = false;
            for (size_t j = 0; j < nd; ++j) {
                fr[j] -= int64_t(llama_lazy_slots_size(ctx, devs[j], nullptr) + llama_fit_unallocated_bytes(ctx));
                over = over || fr[j] < int64_t(params.fit_params_target[dev_idx[j]]);
            }
            if (over) {
                PASCAL_FIRED("0206");
                LOG_INF("kv-plan: n_ctx %u: the target context alone is over the margin, trying a smaller one%s", n_ctx, "\n");
                llama_free(ctx);
                return true;
            }
        }
        llama_context * ctx_dft = nullptr;
        if (model_sep != nullptr) { // 0167: the separate draft's context, built as common_speculative_init_result builds it
            llama_context_params cps = cparams_sep;
            cps.n_ctx     = n_ctx;
            cps.ctx_other = ctx;
            cps.samplers   = nullptr;
            cps.n_samplers = 0;
            ctx_dft = llama_init_from_model(model_sep, cps);
        } else if (spec_mtp) {
            llama_context_params cpd = cparams_dft;
            cpd.n_ctx = n_ctx;
            if (cparams.kv_unified && params.kv_pool_sched && !params.speculative.has_dft() &&
                    llama_model_n_layer_nextn(model) <= 1) {
                cpd.ctx_other = ctx;
                const int32_t w = common_mtp_window(params.speculative.draft.kv_window, getenv("LLAMA_MTP_DRAFT_KV_WINDOW"));
                cpd.n_ctx = common_mtp_fit_cells(n_ctx, w, llama_n_seq_max(ctx), llama_n_batch(ctx),
                        PASCAL_ON("MTP-CTX-FIT", true) ? getenv("LLAMA_MTP_DRAFT_CTX_FIT") : "0");
            }
            ctx_dft = llama_init_from_model(model, cpd);
            if (ctx_dft && cpd.n_ctx < n_ctx && llama_get_ctx_other(ctx_dft) == ctx) {
                llama_free(ctx_dft);
                cpd.n_ctx = n_ctx;
                ctx_dft = llama_init_from_model(model, cpd);
            }
        }
        read_free(fr, nullptr);
        // local patch 0205: measure in the 16384 probe (it fits by construction), count at larger ones
        depth_applies = depth_on && llama_probe_depth_kv(ctx, n_ctx) != 0;
        if (depth_applies) {
            PASCAL_FIRED("0205");
            if (scr_b.empty() && n_ctx == 16384u * n_streams) {
                const uint32_t ka = llama_probe_depth_kv(ctx, n_ctx) / 4, kb = 4 * llama_probe_depth_kv(ctx, n_ctx);
                // Measure only kernel run-time scratch around graph_compute, excluding any one-time scheduler
                // compute-buffer reallocation during graph_reserve_prompt (which probe(n_ctx) already counts).
                std::vector<int64_t> da(nd, 0), db(nd, 0);
                if (llama_probe_depth_scratch(ctx, std::min(ka, n_ctx), devs.data(), nd, da.data()) &&
                        llama_probe_depth_scratch(ctx, std::min(kb, n_ctx), devs.data(), nd, db.data())) {
                    scr_a = da;
                    scr_b.assign(nd, 0);
                    for (size_t j = 0; j < nd; ++j) {
                        scr_b[j] = scr_a[j] + db[j];
                    }
                    scr_ka = std::min(ka, n_ctx);
                    scr_kb = std::min(kb, n_ctx);
                    scr_n  = n_ctx;
                }
            } else if (!scr_b.empty() && n_ctx > scr_n) {
                for (size_t j = 0; j < nd; ++j) {
                    fr[j] -= scratch_at(n_ctx, j);
                }
            }
        }
        // local patch 0206 (Alex_C.T, 2026-12-21): under tensor split 0187e releases a compute buffer to measure a larger
        // reserve and refuses that one when the GPUs cannot hold it, so a large probe can hold no compute buffer at all
        // and read that memory as free; it is allocated on the first batch. Qwen4 with the shared pool: ~600 MiB per GPU
        // let the 0202 search climb from the projected 639k cells to 764k-879k, where a 4K image at depth ran out of
        // memory (643072 passed). Count what the contexts expect but do not hold.
        {
            const size_t unalloc = llama_fit_unallocated_bytes(ctx) + (ctx_dft ? llama_fit_unallocated_bytes(ctx_dft) : 0);
            if (unalloc > 0 && PASCAL_ON("0206", true)) {
                PASCAL_FIRED("0206");
                for (size_t j = 0; j < nd; ++j) {
                    fr[j] -= int64_t(unalloc);
                }
                LOG_INF("kv-plan: n_ctx %u: %.0f MiB of compute buffers per GPU not held at load (0187e), counted as used%s",
                    n_ctx, unalloc / 1048576.0, "\n");
            }
        }
        // local patch 0187f: the decode slots the probe could not reserve are built on demand while decoding; count
        // them always (not only with --fit-lazy), so a larger pool shrinks the KV and never the decode reservation
        std::vector<int64_t> main_short(nd, 0);
        const bool count_lazy = params.fit_params_lazy && PASCAL_ON("FIT-LAZY", true);
        for (size_t j = 0; j < nd; ++j) {
            main_short[j] = int64_t(llama_lazy_slots_size(ctx, devs[j], nullptr));
            if (!count_lazy) {
                fr[j] -= main_short[j];
            }
        }
        if (count_lazy) {
            PASCAL_FIRED("FIT-LAZY");
            // --fit-lazy: compute buffers created on the first decode of a shape are not allocated yet, count them here
            lazy_last.assign(nd, 0);
            int32_t n_lazy = 0;
            for (size_t j = 0; j < nd; ++j) {
                int32_t n_j = 0;
                lazy_last[j] += int64_t(llama_lazy_slots_size(ctx, devs[j], &n_j));
                n_lazy = std::max(n_lazy, n_j);
                if (ctx_dft) {
                    lazy_last[j] += int64_t(llama_lazy_slots_size(ctx_dft, devs[j], &n_j));
                    n_lazy = std::max(n_lazy, n_j);
                }
                fr[j] -= lazy_last[j];
            }
            lazy_shapes = n_lazy;
        }
        if (ctx_dft) {
            llama_free(ctx_dft);
        }
        llama_free(ctx);
        return (!spec_mtp && model_sep == nullptr) || ctx_dft != nullptr;
    };

    std::vector<int64_t> free0, total, freeA, freeB;
    read_free(free0, &total);

    // what the plan may spend on contexts with fr bytes free on GPU j
    auto budget_of = [&](int64_t fr, size_t j) {
        int64_t b = fr - int64_t(params.fit_params_target[dev_idx[j]]);
        if (params.fit_params_util > 0.0f) {
            b = std::min<int64_t>(b, int64_t(double(total[j])*params.fit_params_util) - (total[j] - fr));
        }
        return b;
    };

    // 0215 (Alex_C.T, LLAMA_DIRECT_LOAD_CTX=1): the weights may still be on their way. Their buffers are allocated, so little
    // is missing from free0, but the loader holds streams of its own. While it reads, the only thing decided here is to
    // reuse a stored size. For everything else the weights come first, and the free memory is read again.
    auto weights_first = [&]() -> bool {
        if (!llama_model_load_pending(model)) {
            return true;
        }
        LOG_INF("kv-plan: waiting for the weights, then measuring%s", "\n");
        if (!llama_model_load_wait(model)) {
            return false;
        }
        read_free(free0, nullptr);
        return true;
    };

    // local patch 0203: a stored plan for exactly this setup, verified with one probe
    std::string kvp_key, kvp_hash;
    std::vector<std::filesystem::path> kvp_paths;
    g_kvp_trusted = false;
    if (!kvp_cache_on()) {
        static bool said = false;
        if (!said) {
            LOG_INF("kv-plan cache: off (LLAMA_KV_PLAN_CACHE=0)%s", "\n");
            said = true;
        }
    } else {
        kvp_key  = kvp_cache_key(params, model, cparams, devs, total);
        kvp_hash = kvp_cache_hash(kvp_key);
        kvp_paths = kvp_entry_paths(params.model.path, kvp_cache_dir(), getenv("LLAMA_KV_PLAN_CACHE_DIR") != nullptr, kvp_hash);
        kvp_cache_entry ce;
        std::filesystem::path file;
        for (const auto & p : kvp_paths) {
            if (kvp_entry_load(p, kvp_key, ce)) {
                file = p;
                break;
            }
        }
        if (!file.empty()) {
            // Alex_C_T 0203: a plan at the trained maximum cannot grow, unless its capacity still decides the slots (0113)
            const bool sizes_slots = capacity && params.fit_params_slots != 0 && !cparams.kv_unified && !cparams.embeddings;
            const bool can_grow    = ce.n_ctx < n_cap - n_cap % align || sizes_slots;
            std::vector<int64_t> budget(nd, 0);
            for (size_t j = 0; j < nd && j < ce.free0.size(); ++j) {
                budget[j] = budget_of(ce.free0[j], j);
            }
            size_t j_dev = 0;
            kvp_reuse reuse = kvp_entry_reuse(ce, free0, budget, can_grow && PASCAL_ON("0203", true), j_dev);
            if (llama_model_load_pending(model)) {
                std::vector<int64_t> after = free0;   // at most this much is free once the loader is done
                for (auto & f : after) {
                    f += 64*MiB;
                }
                if (reuse != KVP_REUSE || kvp_entry_reuse(ce, after, budget, can_grow && PASCAL_ON("0203", true), j_dev) != KVP_REUSE) {
                    if (!weights_first()) {
                        return;
                    }
                    reuse = kvp_entry_reuse(ce, free0, budget, can_grow && PASCAL_ON("0203", true), j_dev);
                }
            }
            if (reuse == KVP_MORE_FREE) {
                PASCAL_FIRED("0203");
            }
            if (reuse != KVP_REUSE) {
                LOG_INF("kv-plan cache: STALE %s: %s has %" PRId64 " MiB free, %" PRId64 " MiB when the plan (n_ctx %" PRIu64 ") was measured; planning again%s",
                    kvp_hash.c_str(), ggml_backend_dev_name(devs[j_dev]), free0[j_dev]/MiB,
                    j_dev < ce.free0.size() ? ce.free0[j_dev]/MiB : int64_t(0), ce.n_ctx, "\n");
            } else {
                const char * ev = getenv("LLAMA_KV_PLAN_CACHE_VERIFY");
                g_kvp_file    = file;
                g_kvp_trusted = !(ev && atoi(ev) != 0) && kvp_entry_trust(file);
                if (!g_kvp_trusted && !weights_first()) {
                    return;
                }
                // the first context a process builds carries one-time allocations that stay, and more of them the larger it
                // is (Qwen3.6: +80 MiB after a small one, +1.3 GiB per GPU after a full one), so build a small one first
                std::vector<int64_t> fv;
                probe(4096u * n_streams, fv);
                if (g_kvp_trusted) {
                    cparams.n_ctx = uint32_t(ce.n_ctx);
                    params.n_ctx  = int32_t(ce.n_ctx);
                    cparams.decode_slots_fixed = true;   // local patch 0187f, as below
                    if (capacity) {
                        *capacity = ce.capacity;
                    }
                    PASCAL_FIRED("0203");
                    LOG_INF("kv-plan cache: HIT %s: n_ctx %" PRIu64 " (capacity %" PRIu64 " cells) from %s, nothing changed, not probed (%" PRId64
                        " ms instead of %" PRId64 " ms)%s", kvp_hash.c_str(), ce.n_ctx, ce.capacity, file.string().c_str(),
                        (ggml_time_us() - t_plan_us) / 1000, ce.plan_ms, "\n");
                    if (cparams.kv_unified && params.kv_pool_sched) {
                        LOG_INF("kv-plan: --kv-pool-sched: one shared pool of %" PRIu64 " cells for %u slot(s), any slot up to %u cells%s",
                            ce.n_ctx, std::max<uint32_t>(1, cparams.n_seq_max), (uint32_t) std::min<uint64_t>(ce.n_ctx, n_train), "\n");
                    }
                    return;
                }
                if (depth_applies) {
                    probe(16384u * n_streams, fv);   // local patch 0205: measures the scratch line
                }
                bool fits = probe(uint32_t(ce.n_ctx), fv);
                for (size_t j = 0; fits && j < nd; ++j) {
                    fits = fv[j] >= int64_t(params.fit_params_target[dev_idx[j]]);   // the margin (planning kept 64 MiB more)
                }
                if (fits) {
                    cparams.n_ctx = uint32_t(ce.n_ctx);
                    params.n_ctx  = int32_t(ce.n_ctx);
                    cparams.decode_slots_fixed = true;   // local patch 0187f, as below
                    if (capacity) {
                        *capacity = ce.capacity;
                    }
                    const int64_t ms = (ggml_time_us() - t_plan_us) / 1000;
                    PASCAL_FIRED("0203");
                    LOG_INF("kv-plan cache: HIT %s: n_ctx %" PRIu64 " (capacity %" PRIu64 " cells), one verification probe in %" PRId64
                        " ms instead of the full plan (%" PRId64 " ms when measured)%s", kvp_hash.c_str(), ce.n_ctx, ce.capacity, ms, ce.plan_ms, "\n");
                    if (cparams.kv_unified && params.kv_pool_sched) {
                        LOG_INF("kv-plan: --kv-pool-sched: one shared pool of %" PRIu64 " cells for %u slot(s), any slot up to %u cells%s",
                            ce.n_ctx, std::max<uint32_t>(1, cparams.n_seq_max), (uint32_t) std::min<uint64_t>(ce.n_ctx, n_train), "\n");
                    }
                    return;
                }
                LOG_INF("kv-plan cache: STALE %s: the stored n_ctx %" PRIu64 " no longer verifies; planning again%s", kvp_hash.c_str(), ce.n_ctx, "\n");
            }
        } else {
            LOG_INF("kv-plan cache: MISS %s: planning (stored for the next load of this setup in %s)%s", kvp_hash.c_str(),
                kvp_paths[0].parent_path().string().c_str(), "\n");
        }
    }
    if (!weights_first()) {
        return;
    }
    const uint32_t nA = 4096 * n_streams, nB = 16384 * n_streams;
    if (!probe(nA, freeA) || !probe(nB, freeB)) {
        LOG_WRN("kv-plan: probe context creation failed, keeping the default context size%s", "\n");
        return;
    }
    std::vector<int64_t> avail(nd), fixedA(nd);
    std::vector<double>  slope(nd);
    uint64_t n_best = UINT64_MAX;
    size_t   j_lim  = 0;
    for (size_t j = 0; j < nd; ++j) {
        avail[j]  = budget_of(free0[j], j);
        fixedA[j] = free0[j] - freeA[j];
        slope[j]  = std::max(1.0, double(freeA[j] - freeB[j]) / double(nB - nA));
        const double n_j = double(nA) + double(avail[j] - fixedA[j]) / slope[j];
        const uint64_t n = n_j <= 0.0 ? 0 : uint64_t(n_j);
        if (n < n_best) {
            n_best = n;
            j_lim  = j;
        }
    }
    if (capacity) {
        *capacity = n_best; // local patch 0113
    }
    uint64_t n_ctx = std::min<uint64_t>(n_best, n_cap);
    n_ctx -= n_ctx % align;
    if (n_ctx < align) {
        LOG_WRN("kv-plan: not even %u cells fit the budget, keeping the default context size%s", align, "\n");
        return;
    }
    // verify on the devices and shrink until every GPU keeps its margin
    std::vector<int64_t> freeV;
    bool verified = false;
    uint64_t n_fail = 0;   // local patch 0202: the smallest size that did not verify
    // local patch 0203: planned sizes keep 64 MiB above the margin, a stored plan is reused down to the margin itself,
    // so a few MiB of free-memory drift between loads (driver, other processes) never turns a stored plan stale
    const int64_t headroom = 64*MiB;
    auto deficit_of = [&](const std::vector<int64_t> & fr) {
        int64_t deficit = 0;
        for (size_t j = 0; j < nd; ++j) {
            const int64_t left = fr[j] - (free0[j] - avail[j]) - headroom;   // free memory above the margin / util cap
            if (left < 0) {
                deficit = std::max<int64_t>(deficit, int64_t(double(-left) / slope[j]) + 1);
            }
        }
        return deficit;
    };
    for (int it = 0; it < 6 && n_ctx >= align; ++it) {
        if (!probe(uint32_t(n_ctx), freeV)) {
            n_fail = n_ctx;
            n_ctx = (n_ctx/2) - (n_ctx/2) % align;
            continue;
        }
        const int64_t deficit = deficit_of(freeV);
        if (deficit == 0) {
            verified = true;
            break;
        }
        n_fail = n_ctx;
        n_ctx = n_ctx > uint64_t(deficit) + align ? n_ctx - deficit - align : 0;
        n_ctx -= n_ctx % align;
    }
    if (!verified) {
        LOG_WRN("kv-plan: could not verify a context size, keeping the default context size%s", "\n");
        return;
    }
    // local patch 0202: the projection can also land below the largest size (it is conservative where the compute
    // buffers grow slower than the line); with no failure above the verified size, try 1.5x (up to the cap) so every
    // load converges on the same largest size, whichever way the projection went
    if (PASCAL_ON("0202", true) && n_fail == 0 && n_ctx < n_cap) {
        uint64_t up = std::min<uint64_t>(n_cap, n_ctx + n_ctx / 2);
        up -= up % align;
        std::vector<int64_t> fr_up;
        if (up > n_ctx) {
            if (probe(uint32_t(up), fr_up) && deficit_of(fr_up) == 0) {
                n_ctx = up;
                freeV = fr_up;
            } else {
                n_fail = up;
            }
        }
    }
    // local patch 0202 (Alex_C.T, 2026-12-21): the probes' straight line misses buffers that grow faster at large sizes
    // (the adaptive-ubatch prompt buffers: Qwen3.6, 4 slots, 1048576 cells need 2192 MiB of compute buffers per GPU),
    // so the first verified size can be far below the largest one (halving left 2.5 GiB free per GPU). Bisect between
    // the verified size and the one that failed until they are within ~1.5 %.
    if (PASCAL_ON("0202", true) && n_fail > n_ctx + align) {
        PASCAL_FIRED("0202");
        const uint64_t n_first = n_ctx;
        uint64_t lo = n_ctx, hi = n_fail;
        auto lazy_ok = lazy_last;
        auto shapes_ok = lazy_shapes;
        std::vector<int64_t> fr;
        for (int it = 0; it < 8; ++it) {
            const uint64_t step = std::max<uint64_t>(align, lo / 64);
            if (hi - lo <= step) {
                break;
            }
            uint64_t mid = lo + (hi - lo) / 2;
            mid -= mid % align;
            if (mid <= lo) {
                break;
            }
            if (probe(uint32_t(mid), fr) && deficit_of(fr) == 0) {
                lo = mid;
                freeV = fr;
                lazy_ok = lazy_last;
                shapes_ok = lazy_shapes;
            } else {
                hi = mid;
            }
        }
        lazy_last   = lazy_ok;
        lazy_shapes = shapes_ok;
        n_ctx = lo;
        LOG_INF("kv-plan: bisected the verified size %" PRIu64 " -> %" PRIu64 " cells (%" PRIu64 " does not fit the margins or "
            "cannot be built)%s", n_first, n_ctx, hi, "\n");
    }
    if (cparams.kv_unified && params.kv_pool_sched) {
        const char * refine = getenv("LLAMA_KV_POOL_REFINE");
        if (refine && atoi(refine) == 1) {
            std::vector<int64_t> margin(nd);
            for (size_t j = 0; j < nd; ++j) {
                margin[j] = free0[j] - avail[j];
            }
            auto kept_lazy = lazy_last;
            auto kept_shapes = lazy_shapes;
            const auto before = n_ctx;
            n_ctx = common_kv_refine_pool(uint32_t(n_ctx), n_cap, align, margin, slope, freeV,
                [&](uint32_t n, std::vector<int64_t> & trial) {
                    if (!probe(n, trial)) {
                        return false;
                    }
                    for (size_t j = 0; j < nd; ++j) {
                        if (trial[j] < margin[j]) {
                            return false;
                        }
                    }
                    kept_lazy = lazy_last;
                    kept_shapes = lazy_shapes;
                    return true;
                });
            lazy_last = kept_lazy;
            lazy_shapes = kept_shapes;
            LOG_INF("kv-plan: verified shared pool %" PRIu64 " -> %" PRIu64 " cells with unchanged margins\n", before, n_ctx);
        }
    }
    cparams.n_ctx = uint32_t(n_ctx);
    params.n_ctx  = int32_t(n_ctx);
    cparams.decode_slots_fixed = true;   // local patch 0187f: the KV was sized with the decode slots reserved
    if (!kvp_hash.empty()) {   // local patch 0203
        kvp_cache_entry ce;
        ce.n_ctx    = n_ctx;
        ce.capacity = n_best;
        ce.plan_ms  = (ggml_time_us() - t_plan_us) / 1000;
        ce.free0    = free0;
        bool stored = false;
        for (size_t i = 0; i < kvp_paths.size() && !stored; ++i) {
            stored = kvp_entry_store(kvp_paths[i], kvp_key, ce);
            if (stored) {
                LOG_INF("kv-plan cache: stored %s (plan took %" PRId64 " ms)%s", kvp_paths[i].string().c_str(), ce.plan_ms, "\n");
            }
        }
        if (!stored) {
            LOG_WRN("kv-plan cache: cannot write %s%s", kvp_paths.back().string().c_str(), "\n");
        } else if (kvp_paths.size() > 1) {
            kvp_entry_prune(params.model.path, 4);
        }
    }

    LOG_INF("kv-plan: context size from measured probe contexts (n_ctx %u and %u%s, K %s / V %s); projections, not live-workload measurements%s",
        nA, nB, model_sep ? " + separate draft model and context" : spec_mtp ? " + MTP context" : "", ggml_type_name(cparams.type_k), ggml_type_name(cparams.type_v), "\n");
    for (size_t j = 0; j < nd; ++j) {
        LOG_INF("kv-plan:   %-8s %s: total %6" PRId64 " MiB, free before context %6" PRId64 " MiB, budget %6" PRId64
            " MiB (margin %" PRId64 " MiB%s), context %5" PRId64 " MiB @ %u + %.1f KiB/cell -> %" PRIu64 " cells, verified free %" PRId64 " MiB%s%s",
            ggml_backend_dev_name(devs[j]), ggml_backend_dev_description(devs[j]), total[j]/MiB, free0[j]/MiB, avail[j]/MiB,
            int64_t(params.fit_params_target[dev_idx[j]])/MiB, params.fit_params_util > 0.0f ? ", util cap" : "",
            fixedA[j]/MiB, nA, slope[j]/1024.0,
            uint64_t(std::max(0.0, double(nA) + double(avail[j] - fixedA[j]) / slope[j])), freeV[j]/MiB,
            j == j_lim ? "  <- limits" : "", "\n");
    }
    if (!scr_b.empty()) {   // local patch 0205
        for (size_t j = 0; j < nd; ++j) {
            LOG_INF("kv-plan:   %-8s run-time scratch: %" PRId64 " MiB @ KV %u, %" PRId64 " MiB @ KV %u -> %" PRId64 " MiB at the chosen size (counted)%s",
                ggml_backend_dev_name(devs[j]), scr_a[j]/MiB, scr_ka, scr_b[j]/MiB, scr_kb, scratch_at(uint32_t(n_ctx), j)/MiB, "\n");
        }
    }
    if (params.fit_params_lazy) {
        for (size_t j = 0; j < nd && j < lazy_last.size(); ++j) {
            LOG_INF("kv-plan:   %-8s on-demand decode compute buffers (--fit-lazy, %d shapes) counted: %" PRId64 " MiB at the chosen context%s",
                ggml_backend_dev_name(devs[j]), (int) lazy_shapes, lazy_last[j]/MiB, "\n");
        }
    }
    if (cparams.kv_unified && params.kv_pool_sched) {
        LOG_INF("kv-plan: --kv-pool-sched: one shared pool of %" PRIu64 " cells for %u slot(s), any slot up to %u cells%s",
            n_ctx, std::max<uint32_t>(1, cparams.n_seq_max), (uint32_t) std::min<uint64_t>(n_ctx, n_train), "\n");
    }
    LOG_INF("kv-plan: projected KV capacity %" PRIu64 " cells; model trained context %u x %u slot(s) = %" PRIu64 "; chosen n_ctx %" PRIu64
        " -> %" PRIu64 " cells per sequence (%u stream(s))%s",
        n_best, n_train, cparams.kv_unified && params.kv_pool_sched ? std::max<uint32_t>(1, cparams.n_seq_max) : n_streams,
        n_cap, n_ctx, n_ctx / n_streams, n_streams, "\n");
}

// local patch 0113: add slots while every slot keeps >= 90 % of the trained context
static void common_kv_plan_slots(common_params & params, llama_model * model, llama_context_params & cparams, const uint64_t capacity) {
    if (params.fit_params_slots == 0 || !PASCAL_ON("0113", true) || cparams.kv_unified || cparams.embeddings || cparams.n_ctx == 0 || capacity == 0) {
        return;
    }
    const uint32_t n_train  = llama_model_n_ctx_train(model);
    const double   min_frac = 0.9;
    const uint32_t s0       = std::max<uint32_t>(1, cparams.n_seq_max);
    const uint32_t s_cap    = params.fit_params_slots > 0 ? uint32_t(params.fit_params_slots) : 8u;
    uint32_t s_try = (uint32_t) std::min<uint64_t>(s_cap, uint64_t(double(capacity) / (min_frac * n_train)));
    if (s_try <= s0) {
        LOG_INF("kv-plan: slots: %u (capacity %" PRIu64 " cells = %.2f x the trained context %u; another slot needs >= %.0f %% of it)%s",
            s0, capacity, double(capacity) / n_train, n_train, 100.0*min_frac, "\n");
        return;
    }
    for (; s_try > s0; --s_try) {
        common_params        p = params;
        llama_context_params c = cparams;
        p.n_parallel = int32_t(s_try);
        c.n_seq_max  = s_try;
        c.n_ctx      = 0;
        p.n_ctx      = 0;
        if (params.n_outputs_max > 0) { // the server sizes output rows per slot (server_output_limits)
            p.n_outputs_max = params.n_outputs_max / int32_t(s0) * int32_t(s_try);
            c.n_outputs_max = uint32_t(p.n_outputs_max);
        }
        LOG_INF("kv-plan: slots: trying %u slots (capacity %" PRIu64 " cells at %u)%s", s_try, capacity, s0, "\n");
        common_kv_plan(p, model, c, nullptr);
        if (c.n_ctx != 0 && double(c.n_ctx) / s_try >= min_frac * n_train) {
            PASCAL_FIRED("0113");
            PASCAL_FIRED_MODE("fit-kv-pool", "auto");
            params.n_parallel    = p.n_parallel;
            params.n_ctx         = p.n_ctx;
            params.n_outputs_max = p.n_outputs_max;
            cparams.n_seq_max    = c.n_seq_max;
            cparams.n_ctx        = c.n_ctx;
            cparams.n_outputs_max = c.n_outputs_max;
            LOG_INF("kv-plan: slots: %u -> %u, %u cells per slot (trained context %u)%s", s0, s_try, c.n_ctx / s_try, n_train, "\n");
            return;
        }
        LOG_INF("kv-plan: slots: %u slots would get %u cells each (< %.0f %% of %u), not taken%s", s_try,
            c.n_ctx ? c.n_ctx / s_try : 0u, 100.0*min_frac, n_train, "\n");
    }
}

