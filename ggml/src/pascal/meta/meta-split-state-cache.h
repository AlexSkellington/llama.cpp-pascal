// 0188b: split state resolved from cached source states.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
// local patch 0188b: the split state of a tensor is computed from the split states of its sources (src[], view_src),
// recursively. ggml_backend_meta_buffer_init_tensor fills the cache in allocation order so that the recursion is one level
// deep. A cache entry is lost when the cache of its buffer is cleared (0007: a tensor whose bytes and split state changed);
// a graph that is not allocated again then resolves its tensors lazily through the whole ancestor chain, which can be
// thousands of nodes and overflow the stack. With the 0188 shared arena, the slot graphs share one compute buffer and one
// cache, so the (re)allocation of one slot clears the entries of the others. The sources are now resolved first,
// iteratively in post-order, so the recursion stays shallow whatever the cache holds.
static std::atomic<uint64_t> g_meta_ss_clears{0};

// split ladder fix: an element-wise op (ADD, SUB, MUL, DIV) of a tensor split on axis a and a MIRRORED operand that spans
// the same extent on axis a (gated attention: a split attention output times a mirrored gate). Each device then uses its
// own slice of the mirrored operand, a view at that device's offset on axis a (the per-device strides stay those of the
// mirrored copy, as for the 0153 views). Returns a, or -1 when src i of tensor is not such an operand.
static bool ggml_backend_meta_is_elementwise_bin(const ggml_tensor * tensor) {
    return tensor->op == GGML_OP_ADD || tensor->op == GGML_OP_SUB || tensor->op == GGML_OP_MUL || tensor->op == GGML_OP_DIV ||
        tensor->op == GGML_OP_SET_ROWS;   // Alex_C.T: SET_ROWS slices its row data (src 0) like a binary operand
}

static int ggml_backend_meta_sliced_operand_axis(const ggml_tensor * tensor, int i,
        const ggml_backend_meta_split_state & ss_split, const ggml_backend_meta_split_state & ss_src) {
    if (!ggml_backend_meta_is_elementwise_bin(tensor) || i > 1 || tensor->src[i] == nullptr ||
            (tensor->op == GGML_OP_SET_ROWS && i != 0)) {   // SET_ROWS: never the row indices
        return -1;
    }
    const int a = ss_split.axis;
    if (a < 0 || a >= GGML_MAX_DIMS || ss_split.n_segments != 1 || ss_split.nr[0] != 1 ||
            ss_src.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return -1;
    }
    const ggml_tensor * s = tensor->src[i];
    return s->ne[a] > 1 && s->ne[a] == tensor->ne[a] ? a : -1;
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync);

static bool lp188_ss_cold(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
        return false;
    }
    const ggml_backend_meta_buffer_context * buf_ctx = (const ggml_backend_meta_buffer_context *) t->buffer->context;
    const auto it = buf_ctx->split_state_cache.find(std::make_pair(t, true));
    return it == buf_ctx->split_state_cache.end() || memcmp(it->second.second, (const char *) t, sizeof(it->second.second)) != 0;
}

static const ggml_tensor * lp188_ss_edge(const ggml_tensor * t, int e) {   // the edges that calculate_split_state follows
    const ggml_tensor * c = e < GGML_MAX_SRC ? t->src[e] : t->view_src;
    return c == t ? nullptr : c;
}

static void lp188_ss_prewarm(ggml_backend_meta_simple_tensor_container & stc, const ggml_tensor * root) {
    bool any = false;
    for (int e = 0; e <= GGML_MAX_SRC && !any; e++) {
        any = lp188_ss_cold(lp188_ss_edge(root, e));
    }
    if (!any) {
        return;   // the common case: allocation order, every source is cached
    }
    PASCAL_FIRED("0188b");
    std::vector<std::pair<const ggml_tensor *, int>> st;
    std::unordered_set<const ggml_tensor *> seen;
    for (int pass = 0; pass < 64; pass++) {
        st.clear();
        seen.clear();
        st.emplace_back(root, 0);
        bool restart = false;
        while (!st.empty() && !restart) {
            const size_t k = st.size() - 1;
            const ggml_tensor * t = st[k].first;
            if (st[k].second <= GGML_MAX_SRC) {
                const ggml_tensor * c = lp188_ss_edge(t, st[k].second++);
                if (lp188_ss_cold(c) && seen.insert(c).second) {
                    st.emplace_back(c, 0);
                }
                continue;
            }
            st.pop_back();
            if (t == root) {
                break;   // the caller computes the root itself
            }
            const uint64_t clears = g_meta_ss_clears.load(std::memory_order_relaxed);
            ggml_backend_meta_get_split_state(stc, t, /*assume_sync =*/ true);
            // a cleared cache drops what this pass resolved: walk again from the root
            restart = g_meta_ss_clears.load(std::memory_order_relaxed) != clears;
        }
        if (!restart) {
            return;
        }
    }
}

// Alex_C.T 12-20: on an unsupported placement, print where the one-device data came from (each hop follows the first
// one-device source), so a forced pin that leaks shows its path
static void alexct_meta_trace_none(const ggml_tensor * t) {
    for (int hop = 0; t != nullptr && hop < 32; hop++) {
        GGML_LOG_ERROR("meta:   <- '%s' (%s) %s\n", t->name, ggml_op_name(t->op),
            ggml_backend_meta_split_axis_name(ggml_backend_meta_get_split_state(t, /*assume_sync =*/ true).axis));
        const ggml_tensor * next = nullptr;
        for (int i = 0; i < GGML_MAX_SRC && next == nullptr; i++) {
            const ggml_tensor * c = t->src[i];
            if (c != nullptr && c != t && ggml_backend_meta_get_split_state(c, /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                next = c;
            }
        }
        t = next;
    }
}

// split ladder probe: the names of the statically allocated (weight / cache) one-device tensors that src feeds from
static void ggml_backend_meta_probe_record(const ggml_tensor * src) {
    std::vector<const ggml_tensor *> st = {src};
    std::unordered_set<const ggml_tensor *> seen;
    std::vector<std::string> found;
    while (!st.empty()) {
        const ggml_tensor * t = st.back();
        st.pop_back();
        if (t == nullptr || !seen.insert(t).second) {
            continue;
        }
        const bool is_static = t->buffer != nullptr && ggml_backend_buffer_is_meta(t->buffer) &&
            ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && t->view_src == nullptr;
        if (is_static) {
            if (ggml_backend_meta_get_split_state(t, /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                found.emplace_back(t->name);
            }
            continue;
        }
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (t->src[i] != t) {
                st.push_back(t->src[i]);
            }
        }
        st.push_back(t->view_src);
    }
    std::lock_guard<std::mutex> lock(g_meta_probe_mtx);
    for (auto & n : found) {
        if (g_meta_probe_hits.insert(n).second) {
            g_meta_probe_order.push_back(std::move(n));
        }
    }
}

