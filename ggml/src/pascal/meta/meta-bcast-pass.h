// Alex_C.T meta broadcast pass: a fragment of ggml-backend-meta.cpp (D5 layout), included after
// ggml_backend_meta_get_split_state. Opt-in: LLAMA_META_BCAST_PASS=1. Design: docs/backend/pascal/meta-bcast-pass.md.
//
// A tensor computed on one device (split state NONE, e.g. the output of a matmul with a weight pinned by
// LLAMA_SPLIT_FORCE) may meet only MIRRORED sources and sources on the same device. Where it meets a split or partial
// source, the split state rule asserts. GGML_TENSOR_FLAG_BCAST on that tensor makes it MIRRORED instead: it is computed
// on its device and copied to the others (graph_compute syncs right after it). Split states are worked out at
// allocation, and the flag changes how the tensor is allocated, so it has to be set before allocation: the scheduler
// calls graph_optimize per graph split before it allocates, which is where this pass runs.
//
// Without buffers, a computed tensor's state comes from its sources' states and the op's rule (the same rule
// allocation uses, through g_meta_bcast_pass); weights and caches are allocated already and keep theirs; a tensor the
// split does not compute arrives as a scheduler input copy, MIRRORED. Each round walks the nodes in order; at a node
// where a one-device source meets a split one, it flags the computed tensor behind that source and recomputes it.
// A flag can change consumers that were worked out earlier in the round, so rounds repeat until one adds no flag.

static bool ggml_backend_meta_bcast_pass_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_META_BCAST_PASS");
        return ggml_pascal_meta_transfer_on() && PASCAL_ON("0234", e != nullptr && atoi(e) != 0);
    }();
    return on;
}

// upstream #35367: let the devices optimize the split graph too (node order, lifetimes for every fused kernel, scratch).
// Opt-in here: GGML_PASCAL_META_SCHEDULING=graph-optimize. The longer lifetimes change what the fusions match and the size of the compute buffers.
static bool ggml_backend_meta_forward_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph,
        struct ggml_backend_graph_optimize_params * params) {
    static const bool on = strcmp(ggml_pascal_meta_scheduling_mode(), "graph-optimize") == 0;
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    if (!on || n_backends == 0) {
        return false;
    }

    ggml_backend_t simple_0 = ggml_backend_meta_simple_backend(backend, 0);
    auto graph_optimize_0 = simple_0->iface.graph_optimize;
    if (graph_optimize_0 == nullptr) {
        return false;
    }
    for (size_t j = 1; j < n_backends; j++) {
        if (ggml_backend_meta_simple_backend(backend, j)->iface.graph_optimize != graph_optimize_0) {
            return false;
        }
    }

    PASCAL_FIRED_MODE("meta-scheduling", "graph-optimize");
    graph_optimize_0(simple_0, cgraph, params);
    return true;
}

static void ggml_backend_meta_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph,
        struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    // 0190: without that the devices never see a split graph, so the lifetimes for their fused kernels are asked for here
    if (!ggml_backend_meta_forward_graph_optimize(backend, cgraph, params) && ggml_backend_meta_n_backends(backend) > 0) {
        typedef void (*alloc_deps_fn_t)(struct ggml_cgraph *, struct ggml_backend_graph_optimize_params *);
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(ggml_backend_meta_simple_backend(backend, 0)));
        const auto fn = reg ? (alloc_deps_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_lp_alloc_deps") : nullptr;
        if (fn != nullptr) {
            fn(cgraph, params);
        }
    }
    if (!ggml_backend_meta_bcast_pass_enabled() || cgraph->n_nodes == 0) {
        return;
    }
    PASCAL_FIRED("0234");
    PASCAL_FIRED_MODE("meta-transfer", "auto");
    const int64_t t_start_us = ggml_time_us();

    ggml_backend_meta_bcast_pass pass;
    pass.n_bufs = ggml_backend_meta_n_backends(backend);
    pass.nodes.reserve(cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        pass.nodes.insert(cgraph->nodes[i]);
    }
    const ggml_init_params ip = { /*.mem_size =*/ 0, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_backend_meta_simple_tensor_container stc(ip, 0);   // passed through the recursion only, never used

    auto same_devices = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) {
        for (size_t j = 0; j < pass.n_bufs; j++) {
            if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                return false;
            }
        }
        return true;
    };
    auto forget = [&](const ggml_tensor * t) {
        pass.states.erase(std::make_pair(t, true));
        pass.states.erase(std::make_pair(t, false));
    };

    g_meta_bcast_pass = &pass;
    int n_flags  = 0;   // tensors flagged
    int n_left   = 0;   // clashes the pass cannot fix (a one-device weight or cache meets a split tensor)
    int n_rounds = 0;
    for (bool changed = true; changed && n_rounds < 8; ) {
        changed = false;
        n_left  = 0;
        n_rounds++;
        pass.states.clear();
        for (int i = 0; i < cgraph->n_nodes; i++) {
            ggml_tensor * node = cgraph->nodes[i];
            if (node->buffer != nullptr || ggml_nelements(node) == 0) {
                continue;   // allocated already (a view of a cache) or empty: allocation keeps its rule
            }
            ggml_backend_meta_split_state ss[GGML_MAX_SRC];
            bool any_none = false;
            bool clash    = false;
            int  i_ref    = -1;
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = node->src[k];
                if (src == nullptr || src == node) {
                    continue;
                }
                ss[k] = ggml_nelements(src) == 0 ? ggml_backend_meta_split_state{GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1}
                                                 : ggml_backend_meta_get_split_state(stc, src, /*assume_sync =*/ true);
                if (ss[k].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    if (i_ref < 0) {
                        i_ref = k;
                    } else if (!same_devices(ss[k], ss[i_ref])) {
                        clash = true;
                    }
                    any_none = true;
                } else if (ss[k].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    clash = true;
                }
            }
            if (!(any_none && clash)) {
                ggml_backend_meta_get_split_state(stc, node, /*assume_sync =*/ true);
                continue;
            }
            bool fixed_all = true;
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                const ggml_tensor * src = node->src[k];
                if (src == nullptr || src == node || ss[k].axis != GGML_BACKEND_SPLIT_AXIS_NONE) {
                    continue;
                }
                // flag the tensor that computes the data: a view only shows it
                ggml_tensor * root = const_cast<ggml_tensor *>(src);
                while (root->view_src != nullptr) {
                    root = root->view_src;
                }
                if (root->buffer != nullptr || root->op == GGML_OP_NONE || pass.nodes.count(root) == 0) {
                    fixed_all = false;   // a weight, a cache or an input: not computed here, nothing to broadcast
                    continue;
                }
                if (!(root->flags & GGML_TENSOR_FLAG_BCAST)) {
                    root->flags |= GGML_TENSOR_FLAG_BCAST;
                    n_flags++;
                    changed = true;
                }
                for (const ggml_tensor * t = src; t != nullptr; t = t->view_src) {
                    forget(t);
                }
            }
            if (fixed_all) {
                ggml_backend_meta_get_split_state(stc, node, /*assume_sync =*/ true);
            } else {
                // leave the node to allocation, which reports the placement it cannot build; go on with a stand-in
                n_left++;
                pass.states[std::make_pair((const ggml_tensor *) node, true)]  = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                pass.states[std::make_pair((const ggml_tensor *) node, false)] = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
        }
    }
    g_meta_bcast_pass = nullptr;

    const int64_t t_us = ggml_time_us() - t_start_us;
    static std::atomic<int64_t> last_report{-1};
    const int64_t report = (int64_t) n_flags << 32 | (int64_t) n_left << 16 | n_rounds;
    if (last_report.exchange(report) != report) {
        GGML_LOG_INFO("meta: broadcast pass: %d nodes, %d tensors broadcast, %d placements left to allocation, %d rounds, %.2f ms\n",
            cgraph->n_nodes, n_flags, n_left, n_rounds, t_us / 1000.0);
    }
}
