#pragma once

#include "ggml-pascal.h"

#include <cstdlib>
#include <cstring>

// Auto preserves a subsystem's legacy switches and eligibility rules.
inline const char * ggml_pascal_auto_mode(const char * value, const char * extra = nullptr) {
    if (value && std::strcmp(value, "off") == 0) {
        return "off";
    }
    return value && extra && std::strcmp(value, extra) == 0 ? extra : "auto";
}

inline bool ggml_pascal_mode_on(const char * mode) {
    return std::strcmp(mode, "off") != 0;
}

inline const char * ggml_pascal_fusion_normalize_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_FUSION_NORMALIZE");
        return PASCAL_MODE("fusion-normalize", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_fusion_matvec_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_FUSION_MATVEC");
        return PASCAL_MODE("fusion-matvec", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_fusion_ops_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_FUSION_OPS");
        return PASCAL_MODE("fusion-ops", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_gdn_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_GDN");
        return PASCAL_MODE("gdn-kernels", value && std::strcmp(value, "sm-cols") == 0 ? "sm-cols" : (value && std::strcmp(value, "legacy") == 0 ? "legacy" : ggml_pascal_auto_mode(value, "nc32")));
    }();
    return mode;
}

inline const char * ggml_pascal_hc_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_HC");
        return PASCAL_MODE("hc-execution", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_sampling_selection_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_SAMPLING_SELECTION");
        return PASCAL_MODE("sampling-selection", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_sampling_device_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_SAMPLING_DEVICE");
        return PASCAL_MODE("sampling-device", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_ubatch_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_UBATCH");
        return PASCAL_MODE("ubatch-policy", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_fattn_fp32_tile_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_FATTN_FP32_TILE");
        return PASCAL_MODE("fattn-fp32-tile", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_fattn_guards_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_FATTN_GUARDS");
        return PASCAL_MODE("fattn-guards", ggml_pascal_auto_mode(value));
    }();
    return mode;
}

inline const char * ggml_pascal_indexer_storage_mode() {
    static const char * mode = [] {
        const char * value = std::getenv("GGML_CUDA_PASCAL_INDEXER_STORAGE");
        return PASCAL_MODE("indexer-storage", ggml_pascal_auto_mode(value, "compact"));
    }();
    return mode;
}
