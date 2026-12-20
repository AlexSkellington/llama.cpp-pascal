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

