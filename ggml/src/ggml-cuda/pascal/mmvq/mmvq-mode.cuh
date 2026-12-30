#pragma once

// Unified Pascal MMVQ mode switches (Alex_C.T Pascal fork, docs/backend/pascal/mmvq.md).
// Legacy environment switches remain honored whenever the unified switch is unset.

#include "ggml-pascal.h"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>

static inline const char * pascal_mmvq_dispatch_mode(bool legacy_pf_rpb = false) {
    const char * env = getenv("GGML_CUDA_PASCAL_MMVQ_DISPATCH");
    if (env && *env) {
        if (strcmp(env, "off") == 0)    { return PASCAL_MODE("mmvq-dispatch", "off"); }
        if (strcmp(env, "auto") == 0)   { return PASCAL_MODE("mmvq-dispatch", "auto"); }
        if (strcmp(env, "pf-rpb") == 0) { return PASCAL_MODE("mmvq-dispatch", "pf-rpb"); }
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("Pascal mmvq-dispatch: invalid mode '%s'; using auto\n", env);
        }
    }
    return PASCAL_MODE("mmvq-dispatch", legacy_pf_rpb ? "pf-rpb" : "auto");
}

static inline bool pascal_mmvq_dispatch_enabled() {
    static const bool on = strcmp(pascal_mmvq_dispatch_mode(), "off") != 0;
    return on;
}

static inline const char * pascal_mmvq_dot_mode(int legacy_lowbit = 0) {
    const char * env = getenv("GGML_CUDA_PASCAL_MMVQ_DOT");
    if (env && *env) {
        if (strcmp(env, "off") == 0)         { return PASCAL_MODE("mmvq-dot", "off"); }
        if (strcmp(env, "dp4a") == 0)        { return PASCAL_MODE("mmvq-dot", "dp4a"); }
        if (strcmp(env, "lowbit") == 0)      { return PASCAL_MODE("mmvq-dot", "lowbit"); }
        if (strcmp(env, "lowbit-smem") == 0) { return PASCAL_MODE("mmvq-dot", "lowbit-smem"); }
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("Pascal mmvq-dot: invalid mode '%s'; using dp4a\n", env);
        }
    }
    const char * def = legacy_lowbit >= 2 ? "lowbit-smem" : (legacy_lowbit == 1 ? "lowbit" : "dp4a");
    return PASCAL_MODE("mmvq-dot", def);
}

static inline bool pascal_mmvq_dot_enabled() {
    static const bool on = strcmp(pascal_mmvq_dot_mode(), "off") != 0;
    return on;
}

static inline const char * pascal_mmvq_experts_mode() {
    static const char * selected = [] {
        const char * env = getenv("GGML_CUDA_PASCAL_MMVQ_EXPERTS");
        if (env && *env) {
            if (strcmp(env, "off") == 0)  { return PASCAL_MODE("mmvq-experts", "off"); }
            if (strcmp(env, "auto") == 0) { return PASCAL_MODE("mmvq-experts", "auto"); }
            if (strcmp(env, "rpb8") == 0) { return PASCAL_MODE("mmvq-experts", "rpb8"); }
            GGML_LOG_WARN("Pascal mmvq-experts: invalid mode '%s'; using auto\n", env);
        }
        return PASCAL_MODE("mmvq-experts", "auto");
    }();
    return selected;
}

static inline bool pascal_mmvq_experts_enabled() {
    return strcmp(pascal_mmvq_experts_mode(), "off") != 0;
}

static inline const char * pascal_mmvq_float_mode() {
    static const char * selected = [] {
        const char * env = getenv("GGML_CUDA_PASCAL_MMVQ_FLOAT");
        if (env && *env) {
            if (strcmp(env, "off") == 0)  { return PASCAL_MODE("mmvq-float", "off"); }
            if (strcmp(env, "fp32") == 0) { return PASCAL_MODE("mmvq-float", "fp32"); }
            GGML_LOG_WARN("Pascal mmvq-float: invalid mode '%s'; using fp32\n", env);
        }
        return PASCAL_MODE("mmvq-float", "fp32");
    }();
    return selected;
}

static inline bool pascal_mmvq_float_enabled() {
    return strcmp(pascal_mmvq_float_mode(), "off") != 0;
}