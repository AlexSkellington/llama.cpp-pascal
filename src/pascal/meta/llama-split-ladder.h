// Placement ladder: per-layer placement of tensors the graph can read from one device (LLAMA_SPLIT_LADDER).
// Alex_C.T Pascal fork, D5 category "meta". Fragment of src/llama-model.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
bool llama_split_prefer_layer() {
    static const bool v = [] {
        const char * e = getenv("LLAMA_SPLIT_LADDER");
        if (e != nullptr) {
            if (strcmp(e, "layer") == 0) {
                return true;
            }
            if (strcmp(e, "mirror") != 0) {
                LLAMA_LOG_WARN("%s: LLAMA_SPLIT_LADDER='%s' is not layer or mirror, using mirror\n", "llama_split_prefer_layer", e);
            }
            return false;
        }
        // old name: LLAMA_QWEN4_IDX_UNMIRROR=1 is LLAMA_SPLIT_LADDER=layer
        const char * old = getenv("LLAMA_QWEN4_IDX_UNMIRROR");
        if (old != nullptr && atoi(old) != 0) {
            LLAMA_LOG_WARN("%s: LLAMA_QWEN4_IDX_UNMIRROR=1 is the old name of LLAMA_SPLIT_LADDER=layer and still works; "
                    "use LLAMA_SPLIT_LADDER=layer\n", "llama_split_prefer_layer");
            return true;
        }
        return false;
    }();
    return v;
}

bool llama_model::graph_reads_one_device(const std::string & name) const {
    // a model is listed here when its graph copies what it derives from these tensors to every device
    static const std::regex idx_cache("cache_idx_(k|v|kp)_l\\d*");
    switch (arch) {
        case LLM_ARCH_QWEN4EXP:
            // the QSA lightning indexer: the device that holds a layer's indexer cache scores and picks, the pick list is
            // copied to the other devices and liveness comes from the pool mask (qwen4exp.cpp, build_indexer)
            return std::regex_match(name, idx_cache);
        default:
            return false;
    }
}

bool llama_model::tensor_on_one_device(const std::string & name) const {
    return llama_split_prefer_layer() && graph_reads_one_device(name);
}
