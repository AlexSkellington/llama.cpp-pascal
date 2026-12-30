#pragma once

// Unified Pascal MMQ mode switches (Alex_C.T Pascal fork, docs/backend/pascal/mmq.md).
// Legacy environment switches remain honored whenever the unified switch is unset.

#include "ggml-pascal.h"
#include "ggml-impl.h"

#include <cstdlib>
#include <cstring>

static inline const char * pascal_mmq_tiles_mode(bool legacy_jwide = false) {
    const char * env = getenv("GGML_CUDA_PASCAL_MMQ_TILES");
    if (env && *env) {
        if (strcmp(env, "off") == 0)   { return PASCAL_MODE("mmq-tiles", "off"); }
        if (strcmp(env, "auto") == 0)  { return PASCAL_MODE("mmq-tiles", "auto"); }
        if (strcmp(env, "jwide") == 0) { return PASCAL_MODE("mmq-tiles", "jwide"); }
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("Pascal mmq-tiles: invalid mode '%s'; using auto\n", env);
        }
    }
    return PASCAL_MODE("mmq-tiles", legacy_jwide ? "jwide" : "auto");
}

static inline bool pascal_mmq_tiles_enabled() {
    static const bool on = strcmp(pascal_mmq_tiles_mode(), "off") != 0;
    return on;
}

static inline const char * pascal_mmq_lowbit_mode(bool legacy_wide = false) {
    const char * env = getenv("GGML_CUDA_PASCAL_MMQ_LOWBIT");
    if (env && *env) {
        if (strcmp(env, "off") == 0)  { return PASCAL_MODE("mmq-lowbit", "off"); }
        if (strcmp(env, "dp4a") == 0) { return PASCAL_MODE("mmq-lowbit", "dp4a"); }
        if (strcmp(env, "wide") == 0) { return PASCAL_MODE("mmq-lowbit", "wide"); }
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("Pascal mmq-lowbit: invalid mode '%s'; using dp4a\n", env);
        }
    }
    return PASCAL_MODE("mmq-lowbit", legacy_wide ? "wide" : "dp4a");
}

static inline bool pascal_mmq_lowbit_enabled() {
    static const bool on = strcmp(pascal_mmq_lowbit_mode(), "off") != 0;
    return on;
}

static inline const char * pascal_mmq_arithmetic_env() {
    return getenv("GGML_CUDA_PASCAL_MMQ_ARITHMETIC");
}

static inline bool pascal_mmq_arithmetic_explicit() {
    const char * env = pascal_mmq_arithmetic_env();
    return env && *env;
}

static inline const char * pascal_mmq_arithmetic_mode(const char * legacy_default = "fp32") {
    const char * env = pascal_mmq_arithmetic_env();
    if (env && *env) {
        if (strcmp(env, "off") == 0)        { return PASCAL_MODE("mmq-arithmetic", "off"); }
        if (strcmp(env, "fp32") == 0)       { return PASCAL_MODE("mmq-arithmetic", "fp32"); }
        if (strcmp(env, "dp2a") == 0)       { return PASCAL_MODE("mmq-arithmetic", "dp2a"); }
        if (strcmp(env, "dp2a-w4a16") == 0) { return PASCAL_MODE("mmq-arithmetic", "dp2a-w4a16"); }
        if (strcmp(env, "dp2a-w8a16") == 0) { return PASCAL_MODE("mmq-arithmetic", "dp2a-w8a16"); }
        if (strcmp(env, "pack") == 0)       { return PASCAL_MODE("mmq-arithmetic", "pack"); }
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("Pascal mmq-arithmetic: invalid mode '%s'; using fp32\n", env);
        }
    }
    return PASCAL_MODE("mmq-arithmetic", legacy_default);
}

static inline bool pascal_mmq_arithmetic_enabled() {
    static const bool on = strcmp(pascal_mmq_arithmetic_mode(), "off") != 0;
    return on;
}