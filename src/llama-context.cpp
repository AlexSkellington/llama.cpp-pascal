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

// LLAMA_UB_KV_BUDGET=N: halve n_ubatch (down to 64) until n_ubatch * n_kv <= N, so the indexer and attention buffers
// that grow with n_ubatch * n_kv fit at long context while short prompts keep the full ubatch.
// Applies only to models with a sparse-attention indexer and to n_ctx >= LLAMA_UB_KV_MIN_CTX. Unset or 0 = off.
static uint64_t llama_ub_kv_budget(const llama_model & model, const llama_cparams & cparams) {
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

static uint32_t llama_ub_for_kv(uint32_t n_ubatch, uint64_t n_kv, uint64_t budget) {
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
// tests/pascal-62/ub_calibrate.py writes one. The ubatch used is the smaller of this and the one picked otherwise.
static std::vector<llama_ub_speed_row> llama_ub_speed_load(const llama_model & model) {
    std::vector<llama_ub_speed_row> rows;
    const char * path = getenv("LLAMA_UB_SPEED_TABLE");
    if (!path || !*path) {
        return rows;
    }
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
                "ignored, rerun tests/pascal-62/ub_calibrate.py for this model\n", __func__, path);
    }
    LLAMA_LOG_INFO("%s: LLAMA_UB_SPEED_TABLE: %zu rows for '%s' (model: %s, GPUs: %s)\n", __func__, rows.size(),
            chosen.empty() ? "no match" : chosen.c_str(), mkey.c_str(), gpus.c_str());
    return rows;
}

// LLAMA_UB_KV_LOG: log ubatch changes picked by the KV budget and by 0175
static bool llama_ub_kv_log() {
    static const bool on = getenv("LLAMA_UB_KV_LOG") != nullptr;
    return on;
}

// LLAMA_LP140_DEBUG=1: device-list (0140/0149/0164) decision traces
static bool llama_lp140_debug() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP140_DEBUG"); return e && atoi(e) != 0; }();
    return on;
}

//
// llama_context
//

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

// local patch up33767 (upstream PR #33767, opt-in): LLAMA_MTP_DRAFT_NO_PP=1 turns off pipeline parallelism for the MTP
// draft context. The draft runs one block per step, so the extra scheduler copies only cost memory on a layer split.
// Off by default here because the fit/kv_plan memory estimates were measured with the copies in place.
static bool mtp_draft_no_pp() {
    static const bool on = [] { const char * e = getenv("LLAMA_MTP_DRAFT_NO_PP"); return e && atoi(e) != 0; }();
    return on;
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    ub_speed_rows = llama_ub_speed_load(model);
    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    // delta-net rollback keeps one state and the inputs of the last ubatch; the gdn op replays the kept tokens before the new ones
    cparams.rs_replay = cparams.n_rs_seq > 0 && (
            model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP ||
            model.arch == LLM_ARCH_CLOVER_MOE ||
            // KDA
            model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT ||
            model.arch == LLM_ARCH_BAILINGMOE3 || model.arch == LLM_ARCH_RAON1_MINI);

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.split_overlap           = params.split_overlap;   // local patch 0090
    cparams.decode_slots_fixed      = params.decode_slots_fixed;   // local patch 0187f

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    // local patch 0175: adaptive ubatch, LLAMA_UB_RESERVE overrides an unset n_ubatch_reserve (A/B tests)
    {
        uint32_t res = params.n_ubatch_reserve;
        if (res == 0) {
            if (const char * e = getenv("LLAMA_UB_RESERVE")) {
                res = (uint32_t) strtoul(e, nullptr, 10);
            }
        }
        cparams.n_ubatch_res = res == 0 || !cparams.causal_attn ? cparams.n_ubatch : std::min(res, cparams.n_ubatch);
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;

    // the Hy4 flash pools gather their members from a single KV stream
    if (model.arch == LLM_ARCH_HY_V4_FLASH && !cparams.kv_unified && cparams.n_seq_max > 1) {
        LLAMA_LOG_WARN("%s: %s needs a unified KV cache, the sequences share n_ctx\n", __func__, llm_arch_name(model.arch));
        cparams.kv_unified = true;
    }

    // --kv-unified on a model with a sparse-attention indexer (qwen4exp): the prompt graph's indexer scores and top-k mask
    // are [n_kv, n_ubatch], and n_kv of one shared pool reaches n_ctx where a per-sequence stream reached n_ctx/n_seq_max,
    // so the same ubatch needed n_seq_max times the compute buffers (12-16: the production --kv-unified child left too
    // little for the mmproj and aborted at load). Instead the buffers are sized as without --kv-unified: the full ubatch
    // at one sequence's share of the pool (n_kv_floor = n_ctx/n_seq_max, what a per-sequence stream reserved), and the
    // reserve ubatch at the full pool is divided by n_seq_max so it fits in them. The adaptive ubatch (0175) then runs the
    // full ubatch while the pool's used span stays under about n_ctx/n_seq_max, as the per-sequence cache did for any
    // prompt it could hold. LLAMA_KV_UNIFIED_RES=0 keeps the old reserve.
    if (params.kv_unified && cparams.n_seq_max > 1 && cparams.causal_attn && model.hparams.indexer_top_k > 0) {
        static const bool on = [] { const char * e = getenv("LLAMA_KV_UNIFIED_RES"); return !(e && atoi(e) == 0); }();
        const uint32_t r = std::max<uint32_t>(64, cparams.n_ubatch_res / cparams.n_seq_max);
        if (on && r < cparams.n_ubatch_res) {
            cparams.n_kvu_floor  = GGML_PAD(cparams.n_ctx / cparams.n_seq_max, 256);
            cparams.n_ubatch_kvu = cparams.n_ubatch_res; // what the per-sequence cache reserves (12-16: not n_ubatch,
                                                         // production reserves 256 of 2048 and the 2048 floor did not fit)
            LLAMA_LOG_WARN("%s: --kv-unified: compute buffers sized for ubatch %u at KV %u (one sequence's share, as without "
                    "--kv-unified); reserve ubatch at the full pool %u -> %u, the adaptive ubatch keeps up to %u where it fits "
                    "(LLAMA_KV_UNIFIED_RES=0: old reserve)\n", __func__, cparams.n_ubatch_kvu, cparams.n_kvu_floor,
                    cparams.n_ubatch_res, r, cparams.n_ubatch);
            cparams.n_ubatch_res = r;
        }
    }

    cparams.moe_cache_size      = params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    {
        const char * LLAMA_MOE_RANDOM_ROUTING = getenv("LLAMA_MOE_RANDOM_ROUTING");
        cparams.moe_random_routing = LLAMA_MOE_RANDOM_ROUTING ? (atoi(LLAMA_MOE_RANDOM_ROUTING) != 0) : false;

        if (cparams.moe_random_routing && hparams.n_expert > 0) {
            LLAMA_LOG_WARN("%s: MoE random routing enabled - the output is not valid, use for benchmarks only\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    if (cparams.n_ubatch_res < cparams.n_ubatch) {
        LLAMA_LOG_INFO("%s: n_ubatch_reserve      = %u (adaptive ubatch, 0175)\n", __func__, cparams.n_ubatch_res);
    }
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: rs_replay             = %s\n",   __func__, cparams.rs_replay ? "true" : "false");
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    {
        const int64_t max_nodes = graph_max_nodes();

        gf_res_reserve = std::make_unique<llm_graph_result>(max_nodes);
        for (auto & res : gf_res_prev) {
            res = std::make_unique<llm_graph_result>(max_nodes);
        }
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // local patch 0090: a second meta backend for the lanes, see llama_context::sched_lane. A draft context only
        // gets small ubatches and stays on one lane. The CPU parts of a graph run synchronously outside of the order
        // between the lanes: the KV cache, all layers and the experts must be on the devices.
        if (cparams.split_overlap && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
            if (model.devices.size() == 1 && model.devices[0].is_meta && backends.size() == 1 && cparams.n_ubatch >= lanes_min_tokens &&
                    cparams.offload_kqv && full_offload && !model.has_layer_tensor_overrides() && cparams.moe_cache_size == 0) { // 0157
                backend_lane1.reset(ggml_backend_dev_init(model.devices[0].dev, nullptr));
                if (backend_lane1 && ggml_backend_meta_share_lanes(backends[0].get(), backend_lane1.get())) {
                    lanes = true;
                    LLAMA_LOG_INFO("%s: split overlap (0090): ubatches of at least %u tokens alternate between two schedulers\n", __func__, lanes_min_tokens);
                } else {
                    backend_lane1.reset();
                    LLAMA_LOG_WARN("%s: split overlap needs devices with events, it is not used\n", __func__);
                }
            } else {
                LLAMA_LOG_WARN("%s: split overlap needs split mode tensor, all layers and the KV cache on the devices and a ubatch of at least %u tokens, it is not used\n",
                        __func__, lanes_min_tokens);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        memory.reset(model.create_memory(params_mem, cparams));
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        if (lanes) {   // local patch 0090
            lane_other.backend_ptrs = backend_ptrs;
            lane_other.backend_ptrs[0] = backend_lane1.get();
            for (auto & res : lane_other.gf_res_prev) {
                res = std::make_unique<llm_graph_result>(graph_max_nodes());
            }
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0 && // not supported by the MoE cache
            !(cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && mtp_draft_no_pp()); // upstream #33767, opt-in here

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size, cparams.moe_cache_cpu_share);
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
}

llama_context::~llama_context() {
    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // local patch 0140
    for (int j = 0; j < 2; ++j) {
        if (lp140.lbuf[j])   { ggml_backend_buffer_free(lp140.lbuf[j]); }
        if (lp140.lctx[j])   { ggml_free(lp140.lctx[j]); }
        if (lp140.galloc[j]) { ggml_gallocr_free(lp140.galloc[j]); }
        if (lp140.bbuf[j])   { ggml_backend_buffer_free(lp140.bbuf[j]); }
        if (lp140.bctx[j])   { ggml_free(lp140.bctx[j]); }
        if (lp140.xbuf[j])   { ggml_backend_buffer_free(lp140.xbuf[j]); }
        if (lp140.xctx[j])   { ggml_free(lp140.xctx[j]); }
    }
    for (auto * gc : lp140.pending) { ggml_free(gc); }
    for (auto & c : lp137b.tk) { // LLAMA_MTP_OPT_SAMPLE_CACHE
        if (c.ga) { ggml_gallocr_free(c.ga); }
        if (c.gc) { ggml_free(c.gc); }
    }
    if (lp140.iobuf) { ggml_backend_buffer_free(lp140.iobuf); }
    if (lp140.ioctx) { ggml_free(lp140.ioctx); }

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::lp85_invalidate() {   // local patch 0085 (per-shape MTP schedulers)
    for (auto & s : lp85_pool) {
        s.gf_res->reset();
        s.alloced = nullptr;
    }
}

// LLAMA_LP0085_MAIN: 0 = off, 1 = main-decoder slots for 2..4 tokens, >= 2 = 0185 (1..8 tokens, 16 slots)
static int lp85_main_mode() {
    static const int m = [] { const char * e = getenv("LLAMA_LP0085_MAIN"); return e ? atoi(e) : 0; }();
    return m;
}

static int lp85_slots() {   // local patch 0085: 0 = off
    static const int n = [] {
        const char * on = getenv("LLAMA_LP0085");
        if (on && atoi(on) == 0) {
            return 0;
        }
        const char * sl = getenv("LLAMA_LP0085_SLOTS");
        // local patch 0137: 4 -> 8 (chained draft steps use two more shapes); 0185: 16 with LLAMA_LP0085_MAIN=2
        const int def = lp85_main_mode() >= 2 ? 16 : 8;
        const int v = sl ? atoi(sl) : def;
        return v < 0 ? 0 : (v > 16 ? 16 : v);
    }();
    return n;
}

// per-shape schedulers for short main-decoder batches too (2..4 tokens): a draft whose length changes from step to step
// (--spec-draft-p-min) then reuses a ready graph per width instead of rebuilding the single main graph on every change.
// LLAMA_LP0085_MAIN=1 enables it.
static bool lp85_main() {
    return lp85_main_mode() != 0;
}
// local patch 0185: LLAMA_LP0085_MAIN=2 gives every decode-sized main batch (1..8 tokens, any output count) its own slot,
// so a request's prompt batches no longer evict the decode / verify graphs of the main scheduler
static bool lp85_main_all() {
    return lp85_main_mode() >= 2;
}

// LLAMA_LP0085_MTP_SLOTS=N: at most N lazy slots in an MTP draft context; 0 = lp85_slots()
static int lp85_mtp_slots() {
    static const int n = [] { const char * e = getenv("LLAMA_LP0085_MTP_SLOTS"); return e ? std::max(1, atoi(e)) : 0; }();
    return n;
}

// --fit-lazy: what the lazy 0085 slots of this context can take per device (see lazy_slots_size() in llama-context.h).
// Main-decoder shapes are lazy only without the 0187 reservation; MTP draft contexts keep lazy slots (decode batches of
// at most 32 tokens, at most LLAMA_LP0085_MTP_SLOTS of them). Each slot holds compute buffers of its own sized for its
// shape at the full context, so the estimate measures the graphs of 1..n_slots tokens the way 0187 measures its slots.
size_t llama_context::lazy_slots_size(ggml_backend_dev_t dev, int32_t * n_slots) {
    if (n_slots) {
        *n_slots = 0;
    }
    if (lp85_slots() <= 0 || !memory || cparams.training || model.no_alloc() || lane_active != 0) {
        return 0;
    }
    const auto gt  = ctx_type_to_graph_type(cparams.ctx_type);
    const bool mtp = gt == LLM_GRAPH_TYPE_DECODER_MTP;
    if (!mtp && lp87_on) {
        // local patch 0187f: the reserved slots are in the free memory already; the rest of the ladder is built on demand
        size_t total = 0;
        for (size_t i = 0; i < backend_ptrs.size() && i < lp87_short.size(); ++i) {
            if (!ggml_backend_buft_is_host(backend_buft[i]) && ggml_backend_get_device(backend_ptrs[i]) == dev) {
                total += lp87_short[i];
            }
        }
        if (n_slots) {
            *n_slots = total > 0 ? lp87_missing : 0;
        }
        return total;
    }
    const bool lazy_main = !mtp && lp85_main() && !lp87_on && (gt == LLM_GRAPH_TYPE_DEFAULT || gt == LLM_GRAPH_TYPE_DECODER);
    if (!mtp && !lazy_main) {
        return 0;
    }
    const int mtp_slots = lp85_mtp_slots();
    const int n_max = (mtp && mtp_slots > 0) ? std::min(mtp_slots, lp85_slots()) : lp85_slots();
    const uint32_t tok_min = mtp ? 1u : (lp85_main_all() ? 1u : 2u);
    const uint32_t tok_max = std::min<uint32_t>(mtp ? 32u : (lp85_main_all() ? 8u : 4u), cparams.n_ctx);
    if (n_max <= 0 || tok_max < tok_min) {
        return 0;
    }

    llama_memory_context_ptr mctx = memory->init_full();
    if (!mctx) {
        return 0;
    }
    const size_t n_be = backend_ptrs.size();
    ggml_backend_sched_ptr probe(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), n_be,
            sched_params_cur.max_nodes, sched_params_cur.parallel, sched_params_cur.op_offload));
    size_t total = 0;
    int    n     = 0;
    for (uint32_t t = tok_min; n < n_max; ++n) {
        std::vector<size_t> sizes(n_be, 0);
        if (!lp87_graph(probe.get(), t, mctx.get(), sizes.data())) {
            break;
        }
        for (size_t i = 0; i < n_be; ++i) {
            if (ggml_backend_buft_is_host(backend_buft[i]) || ggml_backend_get_device(backend_ptrs[i]) != dev) {
                continue;
            }
            total += sizes[i];
        }
        t = t < tok_max ? t + 1 : tok_max;
    }
    gf_res_reserve->reset();
    if (n_slots) {
        *n_slots = n;
    }
    return total;
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        // local patch 0185c: the reserve that follows builds on sched_cur(); a 0085 slot left active by the last ubatch
        // (other shape, possibly the other lane) must not be it
        sched_active = nullptr;
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;

    lp85_pool.clear();   // local patch 0085: slots were built for the previous scheduler parameters
    lp88_arena.reset();  // local patch 0188: after the slots that borrow its buffers
    lp87_on = false;     // local patch 0187: sched_reserve() reserves them again
    lp87_n  = 0;
    sched_active = nullptr;
}

void llama_context::sched_reserve() {
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    GGML_ASSERT(lane_active == 0);   // local patch 0090
    sched_reserve_lane();
    if (lanes) {
        lane_switch(1);
        sched_reserve_lane();
        lane_switch(0);
    }

    lp87_reserve();   // local patch 0187
}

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
static void ubatch_prepare_reserve(llama_ubatch & ubatch, uint32_t n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers, uint32_t n_outputs_max_per_seq);   // defined with graph_reserve()

ggml_cgraph * llama_context::lp87_graph(ggml_backend_sched_t s, uint32_t n_tokens, const llama_memory_context_i * mctx, size_t * sizes,
        ggml_gallocr_t arena) {
    ggml_backend_sched_reset(s);

    const auto save_n_outputs = this->n_outputs;
    const auto save_active    = sched_active;

    // as in graph_reserve(): the full memory context holds every sequence, so the batch is a whole number of tokens per
    // sequence (a slot of capacity n is reserved for n tokens rounded up to the number of sequences)
    const uint32_t n_seqs  = std::max<uint32_t>(1, cparams.n_seq_max);
    const uint32_t n_batch = ((n_tokens + n_seqs - 1) / n_seqs) * n_seqs;

    this->n_outputs = n_batch;
    sched_active    = s;   // graph_params() gives sched_cur() to the graph builder

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_batch / n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_batch, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    this->n_outputs = save_n_outputs;
    sched_active    = save_active;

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
    static const bool off = [] { const char * e = getenv("LLAMA_LP0187"); return e && atoi(e) == 0; }();
    static const size_t budget = [] { const char * e = getenv("LLAMA_LP0187_MIB");      return (size_t) (e ? std::max(0, atoi(e)) : 384) * 1024 * 1024; }();
    static const size_t keep   = [] { const char * e = getenv("LLAMA_LP0187_KEEP_MIB"); return (size_t) (e ? std::max(0, atoi(e)) : 768) * 1024 * 1024; }();
    const auto gt = ctx_type_to_graph_type(cparams.ctx_type);

    const bool active = !(off || lane_active != 0 || lp85_slots() <= 0 || !lp85_main() || !memory || cparams.training ||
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
    const bool     kv_short = kv_slots > 0 && kv_slots < cparams.n_ctx_seq;
    if (kv_short) {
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
    static const bool lp88_on = [] { const char * e = getenv("LLAMA_LP0188"); return !(e && atoi(e) == 0); }();
    const bool share = lp88_on && !sched_params_cur.parallel;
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

    resolve_fused_ops(mctx.get(), n_seqs);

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
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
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
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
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
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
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
    if (!graph_reserve(ub, cparams.n_seq_max, std::min(ub, cparams.n_outputs_max), mctx.get(), split_only, sizes)) {
        LLAMA_LOG_WARN("%s: --kv-unified: the ubatch %u at KV %u did not fit, buffers sized for the reserve ubatch only\n",
                __func__, ub, cparams.n_kvu_floor);
        return false;
    }
    return true;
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
    static const bool off = [] { const char * e = getenv("LLAMA_UB_ADAPT"); return e != nullptr && atoi(e) == 0; }();
    if (off) {
        LLAMA_LOG_INFO("%s: adaptive ubatch disabled (LLAMA_UB_ADAPT=0), ubatch %u\n", __func__, res);
        return;
    }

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
        if (!graph_reserve(ub, n_seq_meas, std::max(1u, std::min(ub, std::min(n_seq_meas, ub_n_outputs))), mctx.get(), true, sz.data())) {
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
        if (!mctx || !graph_reserve(tokens, n_seqs, std::min(tokens, cparams.n_outputs_max), mctx.get())) {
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

    LLAMA_LOG_WARN("%s: adaptive ubatch (0175): reserve %u at n_ctx %u, ubatch@max-n_kv:%s%s%s (%d graphs, %.1f ms)\n",
            __func__, res, cparams.n_ctx, ub_table.empty() ? " none" : desc.c_str(),
            ub_table1.empty() ? "" : "; one sequence:", ub_table1.empty() ? "" : desc1.c_str(), n_meas, (ggml_time_us() - t0)/1000.0);
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    if (lane_other.sched) {   // local patch 0090
        ggml_backend_sched_synchronize(lane_other.sched.get());
    }
    for (auto & s : lp85_pool) {   // local patch 0085
        ggml_backend_sched_synchronize(s.sched.get());
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            res->reset();
        }
        gf_res_prev_active = nullptr;
        lp85_invalidate();   // local patch 0085

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = cparams.n_ubatch_res < cparams.n_ubatch ? std::min(cparams.n_ctx, cparams.n_ubatch_res) :   // 0175
            std::min(cparams.n_ctx, llama_ub_for_kv(cparams.n_ubatch, cparams.n_ctx, llama_ub_kv_budget(model, cparams)));

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

// local patch 0045: logits extraction that also handles a reduced-vocabulary MTP draft head (K < n_vocab rows): the K
// values are scattered into the full row, every other token gets -inf (the same mask a grammar applies).
// local patch 0058: logits rows known to hold the 0045 draft pattern (-inf outside the draft ids)
static thread_local std::unordered_set<const float *> lp58_pattern_rows;
static thread_local const int32_t * lp58_ids = nullptr;

static void lp58_forget_all() {
    lp58_pattern_rows.clear();
}

static void lp45_get_logits(ggml_backend_t be, ggml_tensor * t, float * dst, int64_t n_out, int64_t n_vocab,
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
extern "C" {
    bool           ggml_backend_is_meta(ggml_backend_t backend);
    bool           ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf); // local patch 0161
    size_t         ggml_backend_meta_n_backends(ggml_backend_t meta_backend);
    ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index);
    struct ggml_tensor * ggml_backend_meta_tensor_part(const struct ggml_tensor * tensor, size_t index);
    struct ggml_backend_meta_split_state ggml_backend_meta_tensor_split_state(const struct ggml_tensor * tensor);
}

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

static bool lp135_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP135"); return !(e && atoi(e) == 0); }();
    return on;
}

static bool lp66_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_LP66"); return !(e && atoi(e) == 0); }();
    return on;
}

static constexpr int LP66_K = 64;

// local patch 0164: device sampling (0066/0140) on one non-meta CUDA backend (separate drafts, -sm none / layer)
static bool lp164_single_ok(ggml_backend_t be) {
    static const bool on = [] { const char * e = getenv("LLAMA_LP164"); return !(e && atoi(e) == 0); }();
    if (!on || be == nullptr || ggml_backend_is_meta(be)) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg != nullptr && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0;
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
    if (!lp66.pending) {
        return;
    }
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
    static const bool on = [] { const char * e = getenv("LLAMA_LP140"); return !(e && atoi(e) == 0); }();
    return on;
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
    // floats and doubles go into the same blob: one upload, one download per launch
    I[13] = (int) I.size();
    I.resize(I.size() + FB.size(), 0);
    if (!FB.empty()) { memcpy(I.data() + I[13], FB.data(), FB.size()*sizeof(float)); }
    if (I.size() & 1) { I.push_back(0); }
    I[14] = (int) I.size();
    I.resize(I.size() + 2*D.size(), 0);
    memcpy(I.data() + I[14], D.data(), D.size()*sizeof(double));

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

void llama_devs_prepare_verify(llama_context * ctx, llama_sampler * chain, const int32_t * idxs, int32_t n_rows,
                               const llama_token * draft, int32_t n_draft, const llama_token * qid, const float * qp, int32_t qk,
                               const float * u) {
    ctx->lp140_prepare_verify(chain, idxs, n_rows, draft, n_draft, qid, qp, qk, u);
}

int32_t llama_devs_verify_row(llama_context * ctx, int32_t idx, int32_t * decision, int32_t * draws_before, int32_t * draws_after,
                              llama_token * resid) {
    return ctx->lp140_verify_row(idx, decision, draws_before, draws_after, resid);
}

void llama_devs_prepare(llama_context * ctx, llama_sampler * chain, const int32_t * idxs, int32_t n_rows, const llama_token * prefix) {
    ctx->lp140_prepare(chain, idxs, n_rows, prefix);
}

int32_t llama_devs_sample_ith(llama_context * ctx, llama_sampler * chain, int32_t idx, const llama_token * disallowed,
                              int32_t n_disallowed, llama_devs_row * out) {
    return ctx->lp140_sample_ith(chain, idx, disallowed, n_disallowed, out);
}

int32_t llama_devs_candidates_ith(llama_context * ctx, int32_t idx, const llama_token ** ids, const float ** logits) {
    return ctx->lp140_candidates(idx, ids, logits);
}

void llama_devs_set_bans(llama_context * ctx, int32_t idx, const llama_token * ids, int32_t n) {
    ctx->lp140_set_bans(idx, ids, n);
}

int32_t llama_devs_token_probs_ith(llama_context * ctx, int32_t idx, int32_t n_top, llama_token tok, llama_token_data * out) {
    return ctx->lp140_token_probs(idx, n_top, tok, out);
}

const char * llama_devs_reason_str(int32_t r) {
    switch (r) {
        case LLAMA_DEVS_OK:              return "ok";
        case LLAMA_DEVS_OFF:             return "off";
        case LLAMA_DEVS_UNAVAILABLE:     return "no-device-lists";
        case LLAMA_DEVS_MATERIALIZED:    return "host-logits-fetched";
        case LLAMA_DEVS_ROWS:            return "rows";
        case LLAMA_DEVS_LAUNCH:          return "launch";
        case LLAMA_DEVS_BAD_IDX:         return "bad-index";
        case LLAMA_DEVS_NO_PARTS:        return "logits-overwritten";
        case LLAMA_DEVS_OPEN_GRAMMAR:    return "grammar-on-open-chain";
        case LLAMA_DEVS_TOPK_FRONTIER:   return "topk-frontier";
        case LLAMA_DEVS_OPEN_TOPP:       return "top-p-beyond-wide-lists";
        case LLAMA_DEVS_OPEN_DIST:       return "dist-without-truncation";
        case LLAMA_DEVS_MINP_FRONTIER:   return "min-p-frontier";
        case LLAMA_DEVS_TEMP0_FRONTIER:  return "temp0-frontier";
        case LLAMA_DEVS_GREEDY_FRONTIER: return "greedy-frontier";
        case LLAMA_DEVS_OPEN_END:        return "no-truncation";
        case LLAMA_DEVS_TOO_MANY:        return "too-many";
        case LLAMA_DEVS_NAN:             return "nan";
        case LLAMA_DEVS_BAD_OP:          return "bad-op";
        case LLAMA_DEVS_NOT_CHAIN:       return "not-a-chain";
        case LLAMA_DEVS_UNSUPPORTED:     return "unsupported-sampler";
        case LLAMA_DEVS_BACKEND_SAMPLED: return "gpu-backend-sampler";   // local patch 0164b
        case LLAMA_DEVS_BIAS_DUP:        return "duplicate-logit-bias";
        case LLAMA_DEVS_DYNATEMP:        return "dynamic-temperature";
        case LLAMA_DEVS_TOPK_LARGE:      return "top-k-above-128";
        case LLAMA_DEVS_PEN_WINDOW:      return "penalty-window-too-large";
        case LLAMA_DEVS_GRAMMAR_FIRST:   return "grammar-first";
        case LLAMA_DEVS_RBUDGET_FORCING: return "reasoning-budget-forcing";
        case LLAMA_DEVS_GRAMMAR_FALLBACK:return "grammar-resample-on-host";
        default:                         return "?";
    }
}

float * llama_context::get_logits() {
    output_reorder();
    lp66_materialize(); // local patch 0066
    lp140.materialized = true; // local patch 0140

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();
    lp66_materialize(); // local patch 0066
    lp140.materialized = true; // local patch 0140: the host may edit what it got

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_out(), cparams.n_batch + cparams.n_seq_max);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP graphs read the rows, see llm_graph_context::build_inp_embd_state()
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

static bool mtp_tm_enabled();

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    llama_kv_paged_log(); // LLAMA_KV_PAGED: which path the graphs took, once (no-op when the switch is off)
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // local patch 0085: MTP draft shapes get their own scheduler slots
    lp85_slot * slot = nullptr;
    static const int lp137_keymod = [] { const char * e = getenv("LLAMA_LP137_KEYMOD"); const int v = e ? atoi(e) : 2; return v < 1 ? 1 : v; }();
    const int lp137_key = cparams.lp137_step > 0 ? 1 + (cparams.lp137_step - 1) % lp137_keymod : 0; // local patch 0137
    const bool lp85_main_shape = lp85_main() && (gtype == LLM_GRAPH_TYPE_DEFAULT || gtype == LLM_GRAPH_TYPE_DECODER) &&
            (lp85_main_all() ? (ubatch.n_tokens >= 1 && ubatch.n_tokens <= 8) :
                               (ubatch.n_tokens >= 2 && ubatch.n_tokens <= 4 && (uint32_t) n_outputs == ubatch.n_tokens));
    // local patch 0198: above the KV length the slots were sized for, the main scheduler runs the batch (an unknown length
    // counts as above)
    // LLAMA_KV_PAGED: by the cells of the ubatch's own sequences, so a long neighbour in the pool keeps no chat off the slots
    // (only where the graph takes the gather: a unified cache, flash attention, under 8 tokens, see qwen4exp build_qsa_sel)
    static const bool kvp_env_ok = [] {
        const char * u = getenv("LLAMA_QWEN4_IDX_UNMIRROR"); const char * l = getenv("LLAMA_LP173"); const char * m = getenv("LLAMA_LP173_MTP");
        return !(u && atoi(u) != 0) && !(l && l[0] == '0') && !(m && m[0] == '0');
    }();
    const bool kvp = llama_kv_paged() && kvp_env_ok && cparams.kv_unified && cparams.flash_attn && ubatch.n_tokens < 8;
    const bool lp87_long = lp85_main_shape && lp87_on && lp87_kv > 0 &&
            (mctx == nullptr || (kvp ? mctx->get_n_kv_paged_bound() : mctx->get_n_kv_bound()) > lp87_kv);
    if (lp85_slots() > 0 && ((gtype == LLM_GRAPH_TYPE_DECODER_MTP && ubatch.n_tokens <= 32) || (lp85_main_shape && !lp87_long))) {
        for (auto & s : lp85_pool) {
            if (s.gtype == (int) gtype && s.n_tokens == ubatch.n_tokens && s.n_outputs == (uint32_t) n_outputs && s.lp137 == lp137_key &&
                    s.lane == lane_active) {   // 0185c: slots are per lane (their schedulers hold that lane's backends)
                slot = &s;
                break;
            }
        }
        // local patch 0187: a main-decoder shape takes a slot reserved at load whose capacity holds the batch: a free one of
        // the smallest capacity, else the least recently used of that capacity. No scheduler is created or re-created
        // here; with no such slot in this lane the main scheduler runs the batch
        const bool lp87_take = slot == nullptr && lp87_on && lp85_main_shape;
        if (lp87_take) {
            lp85_slot * free_slot = nullptr;
            lp85_slot * used_slot = nullptr;
            for (auto & s : lp85_pool) {
                if (s.lane != lane_active || s.cap < ubatch.n_tokens) {
                    continue;
                }
                if (s.gtype < 0) {
                    if (free_slot == nullptr || s.cap < free_slot->cap) {
                        free_slot = &s;
                    }
                } else if (used_slot == nullptr || s.cap < used_slot->cap || (s.cap == used_slot->cap && s.last_used < used_slot->last_used)) {
                    used_slot = &s;
                }
            }
            slot = (free_slot && (used_slot == nullptr || free_slot->cap <= used_slot->cap)) ? free_slot : used_slot;
            if (slot) {
                slot->gf_res->reset();
                slot->alloced   = nullptr;
                slot->n_tokens  = ubatch.n_tokens;
                slot->n_outputs = (uint32_t) n_outputs;
                slot->lp137     = lp137_key;
                slot->gtype     = (int) gtype;
            }
        }
        if (slot == nullptr && !lp87_take) {
            // LLAMA_LP0085_MTP_SLOTS=N: at most N lazy slots in an MTP draft context (each holds compute buffers of its
            // own, created on the first decode of its shape); default lp85_slots() as before (16 with LLAMA_LP0085_MAIN=2)
            const int mtp_slots = lp85_mtp_slots();
            const int n_slots_max = (mtp_slots > 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) ? std::min(mtp_slots, lp85_slots()) : lp85_slots();
            if ((int) lp85_pool.size() < n_slots_max) {
                lp85_pool.emplace_back();
                slot = &lp85_pool.back();
                slot->sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                        sched_params_cur.max_nodes, sched_params_cur.parallel, sched_params_cur.op_offload));
                ggml_backend_sched_set_copy_callback(slot->sched.get(), sched_copy_experts, this);
                ggml_backend_sched_set_realloc_callback(slot->sched.get(), sched_graph_realloc, this);
                slot->gf_res.reset(new llm_graph_result(sched_params_cur.max_nodes));
            } else {
                slot = &lp85_pool[0];
                for (auto & s : lp85_pool) {
                    if (s.last_used < slot->last_used) {
                        slot = &s;
                    }
                }
                slot->gf_res->reset();
                slot->alloced = nullptr;
                if (slot->lane != lane_active) {   // 0185c: a victim built for the other lane needs this lane's scheduler
                    slot->sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                            sched_params_cur.max_nodes, sched_params_cur.parallel, sched_params_cur.op_offload));
                    ggml_backend_sched_set_copy_callback(slot->sched.get(), sched_copy_experts, this);
                    ggml_backend_sched_set_realloc_callback(slot->sched.get(), sched_graph_realloc, this);
                }
            }
            slot->n_tokens  = ubatch.n_tokens;
            slot->n_outputs = (uint32_t) n_outputs;
            slot->lp137     = lp137_key;
            slot->gtype     = (int) gtype;
            slot->lane      = lane_active; // 0185c
        }
        if (slot) {
            slot->last_used = ++lp85_tick;
        }
    }
    sched_active = slot ? slot->sched.get() : nullptr;

    auto * res = slot ? slot->gf_res.get() : get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    // local patch 0183: LLAMA_GRAPH_REUSE_DEBUG=1 names every graph rebuild and why the previous graph could not be reused
    static const bool lp183_dbg = [] { const char * e = getenv("LLAMA_GRAPH_REUSE_DEBUG"); return e && atoi(e) != 0; }();
    const bool lp183_same_res = slot ? slot->alloced == res : gf_res_prev_active == res;
    const bool lp183_can      = !graph_reuse_disable && lp183_same_res && res->can_reuse(gparams);
    if (lp183_dbg && !lp183_can) {
        LLAMA_LOG_WARN("%s: 0183 graph rebuild: gtype=%d n_tokens=%u n_outputs=%d n_seqs=%u slot=%d reason=%s\n", __func__,
            (int) gtype, ubatch.n_tokens, (int) n_outputs, ubatch.n_seqs, slot ? (int) (slot - lp85_pool.data()) : -1,
            graph_reuse_disable ? "reuse-disabled" : !lp183_same_res ? "other-graph-active" : "can_reuse-false");
    }
    if (lp183_can) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        n_reused++;
    } else {
        if (mtp_tm.b >= 0) {
            mtp_tm.n_rebuild[mtp_tm.b]++;
        }
        if (slot) {   // local patch 0085
            slot->alloced = nullptr;
        } else {
            gf_res_prev_active = nullptr;
        }
        res->reset();

        ggml_backend_sched_reset(sched_cur());
        ggml_backend_sched_set_eval_callback(sched_cur(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        // After a cache edit, re-pooling old keys may grow the gather input without
        // adding graph nodes. Reserve the actual edit shape on the active scheduler.
        // Use a separate graph because scheduling can rewrite cross-backend inputs.
        if (mctx && mctx->needs_edit_reserve()) {
            auto * measure = gf_res_reserve.get();
            measure->reset();
            auto * edit = model.build_graph(graph_params(measure, ubatch, mctx, gtype));
            if (!edit || !ggml_backend_sched_reserve(sched_cur(), edit)) {
                LLAMA_LOG_ERROR("%s: failed to reserve cache edit graph\n", __func__);
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }
        }

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched_cur(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        // local patch 0175: an adaptive ubatch must stay inside the reserved buffers; if a graph ever grew them, the
        // bound was wrong for this memory type: report it and go back to n_ubatch_res for good
        if ((!ub_table.empty() || !ub_table1.empty()) && ubatch.n_tokens > cparams.n_ubatch_res && !slot && ub_ref_size.size() == backend_ptrs.size()) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                const size_t cur = ggml_backend_sched_get_buffer_size(sched_cur(), backend_ptrs[i]);
                if (cur > ub_ref_size[i]) {
                    LLAMA_LOG_WARN("%s: 0175: ubatch %u grew the %s compute buffer %.2f -> %.2f MiB, adaptive ubatch off\n", __func__,
                            ubatch.n_tokens, ggml_backend_name(backend_ptrs[i]), ub_ref_size[i]/1048576.0, cur/1048576.0);
                    ub_table.clear();
                    ub_table1.clear();
                    break;
                }
            }
        }

        // local patch 0187: a reserved slot must hold every graph of its capacity; report it if one ever grew a buffer
        if (slot && slot->cap > 0 && slot->rsize.size() == backend_ptrs.size()) {
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                const size_t cur = ggml_backend_sched_get_buffer_size(sched_cur(), backend_ptrs[i]);
                // local patch 0188: a graph that does not fit into the shared arena gets a buffer of its own
                if (slot->shared && slot->lane == lane_active && !ggml_backend_sched_buffer_borrowed(sched_cur(), backend_ptrs[i])) {
                    LLAMA_LOG_WARN("%s: 0188: decode slot %d (capacity %u, n_tokens=%u n_outputs=%d) left the shared arena: own %s compute buffer of %.2f MiB\n", __func__,
                            (int) (slot - lp85_pool.data()), slot->cap, ubatch.n_tokens, (int) n_outputs, ggml_backend_name(backend_ptrs[i]),
                            cur / 1048576.0);
                    slot->shared   = false;
                    slot->rsize[i] = cur;
                    continue;
                }
                if (cur > slot->rsize[i]) {
                    LLAMA_LOG_WARN("%s: 0187: decode slot %d (capacity %u, n_tokens=%u n_outputs=%d) grew the %s compute buffer %.2f -> %.2f MiB\n", __func__,
                            (int) (slot - lp85_pool.data()), slot->cap, ubatch.n_tokens, (int) n_outputs, ggml_backend_name(backend_ptrs[i]),
                            slot->rsize[i] / 1048576.0, cur / 1048576.0);
                    slot->rsize[i] = cur;
                }
            }
        }

        // LLAMA_BUF_GROW_LOG=1: one line whenever a compute buffer of this context grows after load (main scheduler, a
        // reserved decode slot or a lazily created slot, e.g. the MTP draft shapes), to find the growth in a long fill
        static const bool buf_log = [] { const char * e = getenv("LLAMA_BUF_GROW_LOG"); return e && atoi(e) != 0; }();
        if (buf_log) {
            static std::map<const void *, std::vector<size_t>> buf_seen;
            auto & seen = buf_seen[(const void *) sched_cur()];
            seen.resize(backend_ptrs.size(), 0);
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                const size_t cur = ggml_backend_sched_get_buffer_size(sched_cur(), backend_ptrs[i]);
                if (cur > seen[i]) {
                    LLAMA_LOG_WARN("%s: buf-grow ctx=%s sched=%s%d pool=%zu %s %.2f -> %.2f MiB (gtype=%d n_tokens=%u n_outputs=%d pos0=%d)\n",
                            __func__, cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "mtp" : "main",
                            slot ? "slot" : "main", slot ? (int) (slot - lp85_pool.data()) : -1, lp85_pool.size(),
                            ggml_backend_name(backend_ptrs[i]), seen[i] / 1048576.0, cur / 1048576.0,
                            (int) gtype, ubatch.n_tokens, (int) n_outputs, ubatch.pos ? (int) ubatch.pos[0] : -1);
                    seen[i] = cur;
                }
            }
        }

        if (slot) {   // local patch 0085
            slot->alloced = res;
        } else {
            gf_res_prev_active = res;
        }
    }

    mtp_tm_mark(MTP_TM_BUILD, false); // LLAMA_MTP_STEP_TIMING: slot lookup + graph build/alloc (0 work on reuse)

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    mtp_tm_mark(MTP_TM_INPUTS, false); // host-side input fill (positions, masks, k-pool tables)

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);

    // host time of the compute call (input uploads + its implicit sync + per-device launches + NCCL enqueue), then the
    // device time left after it returns
    mtp_tm_mark(MTP_TM_LAUNCH, false);
    mtp_tm_mark(MTP_TM_GPU, true);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    if (n_tokens > cparams.n_ubatch) {
        LLAMA_LOG_ERROR("%s: the encoder reads the batch in one pass, n_tokens = %u > n_ubatch = %u, increase n_ubatch (-ub)\n",
                __func__, n_tokens, cparams.n_ubatch);
        return -1;
    }

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_cur(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        lp45_get_logits(backend_res, t_logits, logits.data, n_outputs, n_vocab, model.mtp_draft_ids);
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_cur(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    lp66.pending = false; // local patch 0066: nobody asked for the previous full logits
    lp140.valid = false; lp140.materialized = false; lp140.parts_valid = false; lp140.bans.clear(); lp140.epoch++; // local patch 0140
    mtp_tm.b = -1;
    if (mtp_tm_enabled() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && !batch_inp.tokens.empty()) {
        // wait for earlier work first, not counted: each decode is timed alone
        const int b = cparams.lp137_step > 0 ? 0 : 1;
        mtp_tm.b = b;
        const int64_t keep = mtp_tm.us[b][MTP_TM_PREP];
        mtp_tm_mark(MTP_TM_PREP, true);
        mtp_tm.us[b][MTP_TM_PREP] = keep;
        mtp_tm.n_dec[b]++;
        mtp_tm.n_tok[b] += (int64_t) batch_inp.tokens.size();
    }
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    sched_reserve();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    // the ubatch for this batch follows the KV length it reaches (LLAMA_UB_KV_BUDGET)
    llama_pos p_end = 0;
    for (llama_seq_id s = 0; s < (llama_seq_id) cparams.n_seq_max; ++s) {
        p_end = std::max(p_end, balloc->seq_pos_max(s) + 1);
    }
    const uint32_t n_ubatch_kv = llama_ub_for_kv(cparams.n_ubatch, (uint64_t) p_end, llama_ub_kv_budget(model, cparams));
    {
        static uint32_t ub_last = 0;
        if (n_ubatch_kv != ub_last && llama_ub_kv_log()) {
            LLAMA_LOG_WARN("%s: ubatch %u for kv end %d (n_tokens_all %u)\n", __func__, n_ubatch_kv, (int) p_end, n_tokens_all);
            ub_last = n_ubatch_kv;
        }
    }

    // local patch 0175: the largest measured ubatch whose KV length bound fits its table entry, else n_ubatch_res
    uint32_t n_ubatch_use = cparams.n_ubatch_res < cparams.n_ubatch ? cparams.n_ubatch_res : n_ubatch_kv;
    // 0175c: a batch of one sequence uses the single-stream table (non-unified caches)
    int n_seq_batch = 0;
    for (llama_seq_id s = 0; s < (llama_seq_id) cparams.n_seq_max; ++s) {
        n_seq_batch += balloc->seq_pos_max(s) >= 0 ? 1 : 0;
    }
    const bool one_seq = n_seq_batch == 1 && !ub_table1.empty() && n_outputs_all <= 1;   // measured with one output
    const auto & ub_tab = one_seq ? ub_table1 : ub_table;
    // LLAMA_UB_SPEED_TABLE: the fastest measured ubatch at the KV end of this batch caps the pick (causal decode only)
    const bool calibrated = !ub_speed_rows.empty() && cparams.causal_attn && !embd_all;
    uint32_t ub_speed = calibrated ? llama_ub_speed_cap(ub_speed_rows, (uint64_t) p_end) : 0;
    if (!ub_tab.empty() && n_tokens_all > cparams.n_ubatch_res && n_outputs_all <= ub_n_outputs && !embd_all) {
        // the KV length bound of the batch hardly depends on the split: take it from the n_ubatch_res split (kept as the
        // fallback), use the largest ubatch whose limit covers it, and check that split's own bound again (0175b)
        mctx = memory->init_batch(*balloc, cparams.n_ubatch_res, embd_all);
        if (mctx && mctx->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {
            const uint32_t b = mctx->get_n_kv_bound();
            if (calibrated && cparams.kv_unified) {
                ub_speed = llama_ub_speed_cap(ub_speed_rows, (uint64_t) p_end, b);
            }
            for (auto it = ub_tab.rbegin(); it != ub_tab.rend(); ++it) {
                if (it->second != UINT32_MAX && (b == UINT32_MAX || b > it->second)) {
                    continue;
                }
                if (ub_speed != 0 && it->first > ub_speed) {
                    continue;   // fits, but measured slower than a smaller ubatch at this KV length
                }
                llama_memory_context_ptr m = memory->init_batch(*balloc, it->first, embd_all);
                if (m && m->get_status() == LLAMA_MEMORY_STATUS_SUCCESS && (it->second == UINT32_MAX || m->get_n_kv_bound() <= it->second)) {
                    mctx = std::move(m);
                    n_ubatch_use = it->first;
                    break;
                }
            }
        }
        if (n_ubatch_use == cparams.n_ubatch_res) {
            mctx.reset();   // re-split below: an earlier init_batch of a larger ubatch left the batch allocator elsewhere
        }
        if (llama_ub_kv_log()) {
            LLAMA_LOG_WARN("%s: 0175 ubatch %u for %u tokens, kv end %d\n", __func__, n_ubatch_use, n_tokens_all, (int) p_end);
        }
    }

    // a smaller ubatch than the reserved one always fits, so the speed table may also go below n_ubatch_res
    if (ub_speed != 0 && ub_speed < n_ubatch_use && n_tokens_all > ub_speed) {
        if (llama_ub_kv_log()) {
            LLAMA_LOG_WARN("%s: speed table ubatch %u (was %u) for %u tokens, kv end %d\n", __func__, ub_speed, n_ubatch_use,
                    n_tokens_all, (int) p_end);
        }
        n_ubatch_use = ub_speed;
        mctx.reset();
    }

    while (true) {
        if (!mctx) {
            mctx = memory->init_batch(*balloc, n_ubatch_use, embd_all);
        }
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            mctx.reset();   // 0175: re-split after the optimization
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    // ordering for the h_nextn device buffer, as for the layer input buffer
    llama_context * state_src     = has_state_row ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    if (state_src) {
        state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
        if (state_src->ev_h_nextn_written_recorded) {
            ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
        } else {
            state_src->synchronize();
        }
    }
    const bool write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr;
    if (write_h_nextn && ev_h_nextn_read_recorded) {
        ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
    }

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        // local patch 0090: large ubatches alternate between the lanes, also across calls
        if (lanes && ubatch.n_tokens >= lanes_min_tokens) {
            lane_switch(lane_next);
            lane_next ^= 1;
        } else {
            lane_switch(0);
        }

        if (lp140.valid) { lp140.parts_valid = false; } // local patch 0140: this ubatch reuses the logits memory
        lp66_flush(); // local patch 0141: an earlier ubatch deferred its full logits rows, this one reuses their memory

        mtp_tm_mark(MTP_TM_PREP, false); // batch split, KV slot search, output buffer, event waits

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            lane_switch(0);   // local patch 0090
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // local patch 0137 stage B: a chained draft step samples on the devices and feeds the next step there
        // a folded first step (LLAMA_MTP_OPT_FOLD_CATCHUP) has several rows and one output; chained steps have one row
        const bool lp137_now = cparams.lp137_step > 0 && t_logits && n_outputs == 1 && n_outputs_all == 1;
        if (lp137_now) {
            if (!lp137_sample(t_logits, t_h_nextn)) {
                lp137b.failed = true;
            }
            mtp_tm_mark(MTP_TM_PICK, true); // device top-K + merge + draw + h copy for the next step
        }

        {   // local patch 0164 debug: why a decode does / does not build device lists (LLAMA_LP140_DEBUG=1, once per context)
            const bool dbg164 = llama_lp140_debug();
            if (dbg164 && !lp164_dbg_done && t_logits && n_outputs > 0) {
                lp164_dbg_done = true;
                ggml_backend_t br = ggml_backend_sched_get_tensor_backend(sched_cur(), t_logits);
                ggml_backend_dev_t bd = br ? ggml_backend_get_device(br) : nullptr;
                LLAMA_LOG_WARN("lp164 debug: ctx %p split_mode %d backend %s meta %d dev_type %d reg %s single_ok %d lp137_now %d "
                               "logits.data %d needs_raw %d ne0 %lld n_vocab %lld n_out %d prev %lld all %u\n", (void *) this,
                               (int) model.split_mode(), br ? ggml_backend_name(br) : "-", br ? (int) ggml_backend_is_meta(br) : -1,
                               bd ? (int) ggml_backend_dev_type(bd) : -1,
                               bd && ggml_backend_dev_backend_reg(bd) ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(bd)) : "-",
                               (int) lp164_single_ok(br), (int) lp137_now, (int) (logits.data != nullptr),
                               (int) needs_raw_logits(ubatch, sampling.samplers), (long long) t_logits->ne[0], (long long) n_vocab,
                               (int) n_outputs, (long long) n_outputs_prev, (unsigned) n_outputs_all);
            }
        }
        // extract logits
        if (!lp137_now && logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched_cur(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                // local patch 0066: GPU top-K candidates now, full rows only if someone asks
                const bool lp66_try = lp66_enabled() && n_outputs_prev == 0 && (uint32_t) n_outputs == n_outputs_all &&
                                      (t_logits->ne[0] == n_vocab ||   // local patch 0135: + reduced draft heads
                                       (lp135_enabled() && t_logits->ne[0] == (int64_t) model.mtp_draft_ids.size())) &&
                                      (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || lp164_single_ok(backend_res)); // 0164
                if (!(lp66_try && lp66_compute(backend_res, t_logits, n_outputs))) {
                    lp45_get_logits(backend_res, t_logits, logits_out, n_outputs, n_vocab, model.mtp_draft_ids);
                    // local patch 0140: multi-ubatch decodes too (0164: and single-GPU logits)
                    if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || lp164_single_ok(backend_res)) {
                        lp140_lists(backend_res, t_logits, n_outputs, n_outputs_prev, n_outputs_all);
                    }
                }
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched_cur(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (!lp137_now && embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched_cur(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched_cur());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched_cur(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched_cur(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched_cur(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    lane_switch(0);   // local patch 0090

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    if (state_src) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    mtp_tm_mark(MTP_TM_POST, true); // output extraction (logits/top-K lists, h rows to host), events
    mtp_tm.b = -1;

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        lp58_forget_all(); // local patch 0058: new output memory, no row holds the draft pattern
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched_cur(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }
        if (lp140.valid && (int64_t) std::max(i0, i1) < (int64_t) lp140.phys.size()) { // local patch 0140
            std::swap(lp140.phys[i0], lp140.phys[i1]);
        }
        if (lp66.pending && (int64_t) std::max(i0, i1) < lp66.n_out) { // local patch 0066
            std::swap(lp66.phys[i0], lp66.phys[i1]); std::swap(lp66.ids[i0], lp66.ids[i1]);
            std::swap(lp66.vals[i0], lp66.vals[i1]); std::swap(lp66.dev_min[i0], lp66.dev_min[i1]);
            std::swap(lp66.full[i0], lp66.full[i1]);
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes() const {
    uint32_t res = std::max<uint32_t>(1024u, model.graph_nodes_per_tensor()*model.n_tensors());
    for (const auto & lora : model.loras) {
        res += lora->get_n_nodes();
    }

    // the MoE cache adds a lookup to each MoE layer, and a second expert path with a CPU share (up to ~16 tensors per layer),
    // which the per-tensor estimates above do not cover for models with few tensors per layer
    if (cparams.moe_cache_size > 0) {
        res += 32u*model.hparams.n_layer_all;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    return gf_res_prev[n_outputs > 0].get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        res->reset();
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!lp87e_reserve(sched.get(), gf, cparams.n_ctx)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    // LLAMA_RESERVE_LOG=<MiB>: every tensor of a reserved graph of at least that many MiB (its own size), to see
    // what a context's compute buffers are made of (for example why --kv-unified needs more of them)
    static const int reserve_log_mib = [] { const char * e = getenv("LLAMA_RESERVE_LOG"); return e ? std::max(1, atoi(e)) : 0; }();
    if (reserve_log_mib > 0 && !split_only) {
        LLAMA_LOG_WARN("%s: reserve-log ubatch n_tokens %u n_seqs %u n_outputs %u\n", __func__, n_tokens, n_seqs, n_outputs);
        for (int j = 0; j < ggml_graph_n_nodes(gf); ++j) {
            ggml_tensor * t = ggml_graph_node(gf, j);
            if (t->view_src != nullptr || t->data != nullptr) {
                continue;
            }
            const size_t sz = ggml_nbytes(t);
            if (sz >= (size_t) reserve_log_mib * 1048576) {
                LLAMA_LOG_WARN("%s: reserve-log %-28s %-14s %s [%lld, %lld, %lld, %lld] %.2f MiB\n", __func__, t->name,
                        ggml_op_desc(t), ggml_type_name(t->type), (long long) t->ne[0], (long long) t->ne[1],
                        (long long) t->ne[2], (long long) t->ne[3], sz / 1048576.0);
            }
        }
    }

    return gf;
}

// local patch 0187e: under tensor split a compute buffer is a meta buffer, which takes its size on every GPU of the split.
// Measure the plan first (the 0187b discipline) and refuse a buffer that the GPUs cannot hold, so that context creation
// fails cleanly instead of trying it (the kv-plan probes of --fit on create contexts at extrapolated sizes and shrink
// when one fails). Without a meta buffer type nothing is measured. LLAMA_LP0187E_LOG=1 logs every check.
bool llama_context::lp87e_reserve(ggml_backend_sched_t s, ggml_cgraph * gf, uint32_t n_ctx) {
    static const bool log_all = [] { const char * e = getenv("LLAMA_LP0187E_LOG"); return e && atoi(e) != 0; }();

    const int n_be = ggml_backend_sched_get_n_backends(s);
    bool any_meta = false;
    for (int i = 0; i < n_be && !any_meta; ++i) {
        any_meta = ggml_backend_meta_buft_min_free(ggml_backend_sched_get_buffer_type(s, ggml_backend_sched_get_backend(s, i))) != SIZE_MAX;
    }
    if (!any_meta) {
        return ggml_backend_sched_reserve(s, gf);
    }

    // the plan of this graph; a buffer that has to grow is released here (ggml_backend_sched_reserve would release it
    // before allocating the larger one too), one that holds the plan already stays and allocates nothing
    std::vector<size_t> sizes(n_be, 0);
    ggml_backend_sched_reserve_size(s, gf, sizes.data());

    size_t need     = 0;
    size_t min_free = SIZE_MAX;
    std::vector<ggml_backend_buffer_type_t> seen;
    for (int i = 0; i < n_be; ++i) {
        ggml_backend_t             backend = ggml_backend_sched_get_backend(s, i);
        ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(s, backend);
        const size_t f = ggml_backend_meta_buft_min_free(buft);
        if (f == SIZE_MAX || std::find(seen.begin(), seen.end(), buft) != seen.end()) {
            continue;   // not a meta buffer, or the same buffer as an earlier backend
        }
        seen.push_back(buft);
        if (ggml_backend_sched_get_buffer_size(s, backend) > 0) {
            continue;   // kept: holds the plan already
        }
        need    += sizes[i];
        min_free = std::min(min_free, f);
    }
    if (log_all && min_free != SIZE_MAX) {
        LLAMA_LOG_WARN("%s: 0187e: n_ctx %u: compute buffers to allocate %.2f MiB per GPU, smallest GPU free %.2f MiB\n", __func__,
                n_ctx, need / 1048576.0, min_free / 1048576.0);
    }
    if (min_free != SIZE_MAX && need > min_free) {
        LLAMA_LOG_WARN("%s: 0187e: n_ctx %u: the compute buffers need %.2f MiB on every GPU of the split, the smallest has %.2f MiB free; "
                "not allocating (a failed allocation would abort under tensor split)\n", __func__,
                n_ctx, need / 1048576.0, min_free / 1048576.0);
        ggml_backend_sched_reset(s);
        return false;
    }
    // Splitting rewrites cross-backend sources in place. A second split can produce a different plan.
    return ggml_backend_sched_reserve_measured(s);
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched_cur(),   // local patch 0085
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ cparams.embeddings_nextn_dev ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.w_scales    =*/ &model.w_scales,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    decltype(ggml_threadpool_pause) * pause_fn = nullptr;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
        pause_fn = (decltype(ggml_threadpool_pause) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_pause");
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched_cur(), gf);   // local patch 0085
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {
        pause_fn(tp);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    // Later loop passes can select different experts from the same device copy.
    // TODO: copy only the experts needed by each pass (see #32807 and #32809).
    if (lctx->model.arch == LLM_ARCH_INKLING2_LOOP) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && lctx->moe_cache; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (ggml_backend_t backend : backend_ptrs) {   // local patch 0090: the backends of the active lane
                    if (ggml_backend_get_device(backend) == dev_layer) {
                        if (ggml_backend_supports_op(backend, cur)) {
                            ggml_backend_sched_set_tensor_backend(sched_cur(), cur, backend);   // local patch 0085
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

// local patch 0092: pinned staging for host-side sequence state reads/writes (context checkpoints). A pageable
// destination makes every device<->host copy a staged, blocking transfer (measured 57 ms per 63 MiB Qwen3.6 checkpoint
// on the P5000 pair). One process-wide pinned buffer, grown in 64 MiB steps, used for states of 1..512 MiB.
// LLAMA_STATE_PINNED=0 disables it.
struct llama_state_stage {
    ggml_backend_buffer_type_t buft = nullptr;
    ggml_backend_buffer_t      buf  = nullptr;
    size_t                     size = 0;

    static bool enabled() {
        static const bool en = [] {
            const char * e = getenv("LLAMA_STATE_PINNED");
            return e == nullptr || atoi(e) != 0;
        }();
        return en;
    }

    uint8_t * get(size_t n) {
        if (!enabled() || buft == nullptr || n < ((size_t) 1 << 20) || n > ((size_t) 512 << 20)) {
            return nullptr;
        }
        if (n > size) {
            if (buf != nullptr) {
                ggml_backend_buffer_free(buf);
                buf  = nullptr;
                size = 0;
            }
            const size_t step = (size_t) 64 << 20;
            const size_t want = (n + step - 1) / step * step;
            buf = ggml_backend_buft_alloc_buffer(buft, want);
            if (buf == nullptr) {
                return nullptr;
            }
            size = want;
        }
        return (uint8_t *) ggml_backend_buffer_get_base(buf);
    }

    ~llama_state_stage() {
        if (buf != nullptr) {
            ggml_backend_buffer_free(buf);
        }
    }
};

static llama_state_stage & llama_state_stage_get() {
    static llama_state_stage stage;
    return stage;
}

static void llama_state_stage_init(const llama_model & model) {
    auto & st = llama_state_stage_get();
    if (st.buft == nullptr && !model.devices.empty()) {
        st.buft = ggml_backend_dev_host_buffer_type(model.devices[0].dev);
    }
}

// local patch 0124: one stream sync per device for a batched state copy + multi-threaded stage memcpy
static void llama_state_defer_sync(bool begin) {
    using fn_t = void (*)(void);
    static fn_t fb = nullptr;
    static fn_t fe = nullptr;
    static const bool init = [] {
        const char * e = getenv("LLAMA_STATE_DEFER");
        if (e != nullptr && atoi(e) == 0) {
            return true;
        }
        ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
        if (reg != nullptr) {
            fb = (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_defer_sync_begin");
            fe = (fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_defer_sync_end");
            if (fb == nullptr || fe == nullptr) {
                fb = fe = nullptr;
            }
        }
        return true;
    }();
    GGML_UNUSED(init);
    if (begin) {
        if (fb) { fb(); }
    } else {
        if (fe) { fe(); }
    }
}

static bool llama_ckpt_timing() {
    static const bool on = [] { const char * e = getenv("LLAMA_CKPT_TIMING"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// copy n ranges (dst_base + off[i] <- src_base + off[i], sz[i] bytes) on up to LLAMA_STATE_MEMCPY_THREADS threads (default 8)
template <typename F>
static void llama_state_par_ranges(size_t n, size_t total, F && copy_range) {
    static const int n_thr = [] {
        const char * e = getenv("LLAMA_STATE_MEMCPY_THREADS");
        return std::max(1, e != nullptr ? atoi(e) : 8);
    }();
    if (n_thr <= 1 || total < ((size_t) 8 << 20) || n < 2) {
        for (size_t i = 0; i < n; ++i) {
            copy_range(i);
        }
        return;
    }
    std::atomic<size_t> next{0};
    auto work = [&] {
        for (size_t i = next.fetch_add(1); i < n; i = next.fetch_add(1)) {
            copy_range(i);
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(n_thr - 1);
    for (int t = 1; t < n_thr; ++t) {
        pool.emplace_back(work);
    }
    work();
    for (auto & th : pool) {
        th.join();
    }
}

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        size_t end = 0;   // local patch 0092
        for (const auto & winfo : winfos) {
            end = std::max(end, winfo.data_offset + winfo.size);
        }
        uint8_t * stage = llama_state_stage_get().get(end);
        const int64_t t0 = llama_ckpt_timing() ? ggml_time_us() : 0;
        llama_state_defer_sync(true);    // local patch 0124
        ggml_backend_tensor_get_n(const_tensors.data(), stage != nullptr ? stage : base_ptr, offsets.data(), sizes.data(),
            data_offsets.data(), winfos.size());
        llama_state_defer_sync(false);
        const int64_t t1 = llama_ckpt_timing() ? ggml_time_us() : 0;
        if (stage != nullptr) {
            llama_state_par_ranges(winfos.size(), end, [&](size_t i) {
                memcpy(base_ptr + winfos[i].data_offset, stage + winfos[i].data_offset, winfos[i].size);
            });
        }
        if (llama_ckpt_timing()) {
            LLAMA_LOG_WARN("%s: state read %zu copies %.1f MiB: device copies %.2f ms, stage memcpy %.2f ms\n", __func__,
                winfos.size(), end/1048576.0, (t1 - t0)/1000.0, (ggml_time_us() - t1)/1000.0);
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        size_t end = 0;   // local patch 0092
        for (const auto & rinfo : rinfos) {
            end = std::max(end, rinfo.data_offset + rinfo.size);
        }
        uint8_t * stage = llama_state_stage_get().get(end);
        if (stage != nullptr) {
            llama_state_par_ranges(rinfos.size(), end, [&](size_t i) {   // local patch 0124
                memcpy(stage + rinfos[i].data_offset, base_ptr + rinfos[i].data_offset, rinfos[i].size);
            });
        }
        llama_state_defer_sync(true);    // local patch 0124
        ggml_backend_tensor_set_n(tensors.data(), stage != nullptr ? stage : base_ptr, offsets.data(), sizes.data(),
            data_offsets.data(), rinfos.size());
        llama_state_defer_sync(false);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    llama_state_stage_init(model);   // local patch 0092
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    llama_state_stage_init(model);   // local patch 0092
    std::unique_ptr<llama_io_read_i> io = std::make_unique<llama_io_read_host>(src, size);

    try {
        if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
            // read the magic and the src seq_id with the host io, then switch to the device io
            uint32_t magic_read;
            io->read(&magic_read, sizeof(magic_read));
            if (io_magic != magic_read) {
                throw std::runtime_error("wrong sequence state magic");
            }

            llama_seq_id seq_id_read;
            io->read(&seq_id_read, sizeof(seq_id_read));

            const auto it = mem_storage.find(seq_id_read);
            if (it == mem_storage.end()) {
                throw std::runtime_error(format("no device state stored for seq_id %d", seq_id_read));
            }

            io = std::make_unique<llama_io_read_device>(src, size, it->second);
        }

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i] * (lanes ? 2 : 1);   // local patch 0090: lane 1 reserves the same
            if (i < lp87_exp_size.size()) {
                ret[buft].compute += lp87_exp_size[i];   // local patch 0187: the decode slots
            }
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (lane_other.sched) {   // local patch 0090
            for (ggml_backend_t backend : lane_other.backend_ptrs) {
                ggml_backend_buffer_type_t buft = ggml_backend_sched_get_buffer_type(lane_other.sched.get(), backend);
                ret[buft].compute += ggml_backend_sched_get_buffer_size(lane_other.sched.get(), backend);
            }
        }
        for (const auto & s : lp85_pool) {   // local patch 0187: 0085 slots hold their own compute buffers
            if (!s.sched) {
                continue;
            }
            const auto & bp = (s.lane == lane_active || !lane_other.sched) ? backend_ptrs : lane_other.backend_ptrs;
            for (ggml_backend_t backend : bp) {
                if (ggml_backend_sched_buffer_borrowed(s.sched.get(), backend)) {
                    continue;   // local patch 0188: the shared arena, counted once below
                }
                ggml_backend_buffer_type_t buft = ggml_backend_sched_get_buffer_type(s.sched.get(), backend);
                ret[buft].compute += ggml_backend_sched_get_buffer_size(s.sched.get(), backend);
            }
        }
        if (lp88_arena) {   // local patch 0188
            std::vector<size_t> asize(backend_buft.size(), 0);
            ggml_gallocr_arena_size(lp88_arena.get(), asize.data());
            for (size_t i = 0; i < backend_buft.size(); ++i) {
                ret[backend_buft[i]].compute += asize[i];
            }
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch_ext                & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.clear();
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            const int32_t   idx = batch.add_token(0);
            const llama_pos pos = pos_ctx + pos_batch;
            if (idx < 0 || !batch.set_token_id(idx, tokens[pos_ctx + pos_batch])) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
            batch.set_token_pos(idx, &pos);
            batch.set_output(idx, true);
        }

        if (!balloc->init(batch, model.vocab, true)) {
            LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
            return;
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    llama_batch_ext batch(this);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_ubatch_reserve            =*/ 0,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.split_overlap               =*/ false,   // local patch 0090
        /*.decode_slots_fixed          =*/ false,   // local patch 0187f
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

// ---- local patch 0137 ----------------------------------------------------------------------------------------------
static bool mtp_tm_enabled() {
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

void llama_mtp_chain_step(llama_context * ctx, int32_t step, float u) {
    ctx->lp137_set_step(step, u);
}

bool llama_mtp_chain_feed(llama_context * ctx, llama_token row, const float * h, int32_t n_embd) {
    return ctx->lp137_feed(row, h, n_embd);
}

bool llama_mtp_chain_results(llama_context * ctx, int32_t n, int32_t * rows, int32_t * ids, float * p, int32_t k) {
    return ctx->lp137_results(n, rows, ids, p, k);
}

llama_token llama_mtp_chain_row_token(llama_context * ctx, int32_t row) {
    return ctx->lp137_row_token(row);
}

int32_t llama_mtp_step_timing(llama_context * ctx, int64_t * out, int32_t n, bool reset) {
    return ctx->mtp_tm_get(out, n, reset);
}

bool llama_mtp_chain_init(llama_context * ctx) {
    return ctx->lp137_init();
}

llama_token llama_mtp_chain_token(llama_context * ctx, llama_token id) {
    return ctx->lp137_token(id);
}

int32_t llama_get_logits_topk_ith(llama_context * ctx, int32_t i, int32_t k, const int32_t ** ids, const float ** logits) {
    return ctx->lp66_topk_ith(i, k, ids, logits); // local patch 0066
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_nextn_ith_nosync(llama_context * ctx, int32_t i) {   // local patch 0126
    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

void llama_kv_layout(const struct llama_context * ctx, bool * kv_unified, uint32_t * n_ctx_seq, uint32_t * lp0198_kv) {
    ctx->kv_layout(kv_unified, n_ctx_seq, lp0198_kv);
}

size_t llama_lazy_slots_size(struct llama_context * ctx, ggml_backend_dev_t dev, int32_t * n_slots) {
    return ctx->lazy_slots_size(dev, n_slots);
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
