// Placement ladder: per-layer placement of caches the graph can keep on one device (LLAMA_SPLIT_LADDER).
// Alex_C.T Pascal fork, D5 category "meta". Fragment of src/llama-model.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
bool llama_split_prefer_layer() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_SPLIT_LADDER");
        if (e != nullptr) {
            if (strcmp(e, "layer") == 0) {
                return true;
            }
            if (strcmp(e, "mirror") == 0) {
                return false;
            }
            LLAMA_LOG_WARN("%s: LLAMA_SPLIT_LADDER='%s' is not layer or mirror, using layer (the default)\n", "llama_split_prefer_layer", e);
            return true;
        }
        // old name: LLAMA_QWEN4_IDX_UNMIRROR=1 is LLAMA_SPLIT_LADDER=layer (the default now), =0 is LLAMA_SPLIT_LADDER=mirror
        const char * old = getenv("LLAMA_QWEN4_IDX_UNMIRROR");
        if (old != nullptr) {
            const bool layer = atoi(old) != 0;
            LLAMA_LOG_WARN("%s: LLAMA_QWEN4_IDX_UNMIRROR=%s is the old name of LLAMA_SPLIT_LADDER=%s and still works; "
                    "use LLAMA_SPLIT_LADDER\n", "llama_split_prefer_layer", old, layer ? "layer" : "mirror");
            return layer;
        }
        return true;   // the ladder order is the default: split, else one device per layer, else mirrored
    }();
    static const bool on = PASCAL_ON("QWEN4-IDX-UNMIRROR", v);
    return on;
}

std::string llama_model::split_ladder_group(const std::string & name) {
    // the name without its layer number: "cache_idx_k_l12" -> "cache_idx_k_l"
    size_t end = name.size();
    while (end > 0 && name[end - 1] >= '0' && name[end - 1] <= '9') {
        end--;
    }
    return name.substr(0, end);
}

bool llama_model::tensor_on_one_device(const std::string & name) const {
    // what the placement decided for this tensor (llama_meta_device_get_split_state records it when the cache is
    // allocated); with one device or -sm layer nothing is recorded, so the graph keeps its plain path
    if (split_mode() != LLAMA_SPLIT_MODE_TENSOR || get_split_state_ud.n_devices < 2) {
        return false;
    }
    std::lock_guard<std::mutex> lock(split_ladder->mtx);
    return split_ladder->layer.count(name) != 0;
}
