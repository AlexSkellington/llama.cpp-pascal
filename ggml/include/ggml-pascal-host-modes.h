#pragma once

#include "ggml-pascal-modes.h"

inline bool ggml_pascal_fit_planning_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_FIT_PLANNING");
        return ggml_pascal_mode_on(PASCAL_MODE("fit-planning", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_fit_kv_pool_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_FIT_KV_POOL");
        return ggml_pascal_mode_on(PASCAL_MODE("fit-kv-pool", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_fit_decode_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_FIT_DECODE");
        return ggml_pascal_mode_on(PASCAL_MODE("fit-decode", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_meta_placement_on() {
    static const bool on = [] {
        const char * value = std::getenv("GGML_PASCAL_META_PLACEMENT");
        return ggml_pascal_mode_on(PASCAL_MODE("meta-placement", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

// graph-optimize: auto, and the devices also optimize the graph of a tensor split (upstream #35367)
inline const char * ggml_pascal_meta_scheduling_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_PASCAL_META_SCHEDULING");
        return PASCAL_MODE("meta-scheduling", ggml_pascal_auto_mode(value, "graph-optimize"));
    }();
    return mode;
}

inline bool ggml_pascal_meta_scheduling_on() {
    return ggml_pascal_mode_on(ggml_pascal_meta_scheduling_mode());
}

inline bool ggml_pascal_meta_memory_on() {
    static const bool on = [] {
        const char * value = std::getenv("GGML_PASCAL_META_MEMORY");
        return ggml_pascal_mode_on(PASCAL_MODE("meta-memory", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_meta_transfer_on() {
    static const bool on = [] {
        const char * value = std::getenv("GGML_PASCAL_META_TRANSFER");
        return ggml_pascal_mode_on(PASCAL_MODE("meta-transfer", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_spec_model_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_SPEC_MODEL");
        return ggml_pascal_mode_on(PASCAL_MODE("spec-model", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_spec_execution_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_SPEC_EXECUTION");
        return ggml_pascal_mode_on(PASCAL_MODE("spec-execution", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_spec_policy_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_SPEC_POLICY");
        return ggml_pascal_mode_on(PASCAL_MODE("spec-policy", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_server_cache_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_SERVER_CACHE");
        return ggml_pascal_mode_on(PASCAL_MODE("server-cache", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_server_requests_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_SERVER_REQUESTS");
        return ggml_pascal_mode_on(PASCAL_MODE("server-requests", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_diag_tracing_on() {
    static const bool on = [] {
        const char * value = std::getenv("GGML_PASCAL_DIAG_TRACING");
        return ggml_pascal_mode_on(PASCAL_MODE("diag-tracing", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_diag_state_on() {
    static const bool on = [] {
        const char * value = std::getenv("GGML_PASCAL_DIAG_STATE");
        return ggml_pascal_mode_on(PASCAL_MODE("diag-state", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_load_model_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_LOAD_MODEL");
        return ggml_pascal_mode_on(PASCAL_MODE("load-model", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_mtmd_projector_on() {
    static const bool on = [] {
        const char * value = std::getenv("LLAMA_PASCAL_MTMD_PROJECTOR");
        return ggml_pascal_mode_on(PASCAL_MODE("mtmd-projector", ggml_pascal_auto_mode(value)));
    }();
    return on;
}

inline bool ggml_pascal_dp2a_decode_only_requested() {
    static const bool requested = [] {
        const char * pv = std::getenv("GGML_CUDA_PASCAL_FATTN_DECODE_PV");
        const char * qk = std::getenv("GGML_CUDA_PASCAL_FATTN_DECODE_QK");
        return pv && std::strcmp(pv, "dp2a-decode") == 0 && qk && std::strcmp(qk, "dp2a") == 0;
    }();
    return requested;
}
