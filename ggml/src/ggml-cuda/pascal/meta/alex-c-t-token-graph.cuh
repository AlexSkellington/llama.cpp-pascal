// Alex_C.T 0219: one CUDA graph per device and token under tensor split (-sm tensor, two GPUs, decode-sized graphs).
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-cuda/ggml-cuda.cu, included before ggml_backend_cuda_graph_compute.
//
// The meta backend cuts a token into one subgraph per AllReduce (about two per layer). Without this patch each device thread
// launches every subgraph as its own CUDA graph, then its half of the AllReduce, then meets the other thread at a spin
// barrier (0170b/c), so a token costs the host two launches and a barrier per AllReduce. When the GPUs are faster than the host
// can enqueue, they wait for it, which is why a card with more SMs (P6000: 30) gains little at decode over one with 20.
// With GGML_META_ALEX_C_T_TOKEN_GRAPH=1, when every subgraph of a device would replay its CUDA graph unchanged, the whole
// sequence (subgraphs and AllReduce halves) is captured once as one CUDA graph and then replayed with one launch per token.
// The captured kernels are the ones the subgraph graphs hold; the AllReduce halves wait for each other on the GPUs (0029),
// so no host barrier is needed. A token graph is used only while the CUDA graph of every subgraph is valid (same capture),
// so a change of shapes or addresses falls back to the per-subgraph path, which re-captures, and the next token captures again.

struct Alex_C_T_tg_outer {
    cudaGraphExec_t           exec   = nullptr;
    bool                      failed = false;  // the capture did not work once: never again for this sequence
    std::vector<const void *> keys;            // CUDA graph keys of the subgraphs
    std::vector<uint64_t>     ids;             // and the ids of their captures
    int64_t                   used   = 0;
    uint64_t                  n_captures = 0;
};

struct Alex_C_T_tg_state {
    bool                                                    capturing = false;
    uint64_t                                                n_sequences = 0;  // sequences captured at least once
    int                                                     prep_nodes = 0;   // nodes of the prepared subgraphs
    std::pair<const void *, int>                            prep_key  = { nullptr, 0 };
    std::vector<const void *>                               prep_keys;
    std::vector<uint64_t>                                   prep_ids;
    std::map<std::pair<const void *, int>, Alex_C_T_tg_outer> outer;

    ~Alex_C_T_tg_state() {
        for (auto & [k, o] : outer) {
            if (o.exec != nullptr) {
                (void) cudaGraphExecDestroy(o.exec);
            }
        }
    }
};

static bool Alex_C_T_tg_capturing(const ggml_backend_cuda_context * ctx) {
    return ctx->Alex_C_T_tg && static_cast<const Alex_C_T_tg_state *>(ctx->Alex_C_T_tg.get())->capturing;
}

static Alex_C_T_tg_state & Alex_C_T_tg_get(ggml_backend_cuda_context * ctx) {
    if (!ctx->Alex_C_T_tg) {
        ctx->Alex_C_T_tg = std::make_shared<Alex_C_T_tg_state>();
    }
    return *static_cast<Alex_C_T_tg_state *>(ctx->Alex_C_T_tg.get());
}

// in ggml_backend_cuda_graph_compute: true when the decision is already taken (inside a token capture: run directly;
// after Alex_C_T_tg_prepare: the decision it took, so the warmup state is not advanced twice)
static bool Alex_C_T_tg_take(ggml_backend_cuda_context * ctx, const void * key, bool & use, bool & update) {
    if (!ctx->Alex_C_T_tg) {
        return false;
    }
    Alex_C_T_tg_state & st = Alex_C_T_tg_get(ctx);
    if (st.capturing) {
        use    = false;
        update = false;
        return true;
    }
    auto it = ctx->cuda_graphs.find(key);
    if (it == ctx->cuda_graphs.end() || it->second->Alex_C_T_pending < 0) {
        return false;
    }
    use    = it->second->Alex_C_T_pending == 1;
    update = it->second->Alex_C_T_pending_update;
    it->second->Alex_C_T_pending = -1;
    return true;
}

static void Alex_C_T_tg_clear_pending(ggml_backend_cuda_context * ctx, Alex_C_T_tg_state & st) {
    for (const void * k : st.prep_keys) {
        auto it = ctx->cuda_graphs.find(k);
        if (it != ctx->cuda_graphs.end()) {
            it->second->Alex_C_T_pending = -1;
        }
    }
}

// 0: the token graph is valid, launch it; 1: every subgraph would replay, capture the token graph; 2 and up: run the
// subgraphs as before, because 2: a subgraph runs without a CUDA graph this time (warmup, or its shapes or addresses
// changed), 3: a subgraph's CUDA graph is captured again now, 4: a subgraph has no capture yet, 5: the token capture
// of this sequence failed before. Takes the CUDA graph decision of every subgraph now; with 2 and up the computes that
// follow use those decisions.
static int ggml_backend_cuda_alex_c_t_tg_prepare(ggml_backend_t backend, ggml_cgraph ** cgraphs, int n) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    Alex_C_T_tg_state & st = Alex_C_T_tg_get(ctx);
    st.prep_keys.clear();
    st.prep_ids.clear();
    st.prep_nodes = 0;
    int reason = n > 0 ? 0 : 2;
    for (int i = 0; i < n; i++) {
        const void * key = ggml_cuda_graph_get_key(cgraphs[i]);
        bool use = false, update = false;
        ggml_cuda_graph_decide(ctx, cgraphs[i], key, use, update);
        ggml_cuda_graph * g = ctx->cuda_graph(key);
        g->Alex_C_T_pending        = use ? 1 : 0;
        g->Alex_C_T_pending_update = update;
        st.prep_keys.push_back(key);
        st.prep_ids.push_back(g->Alex_C_T_capture_id);
        st.prep_nodes += cgraphs[i]->n_nodes;
        const int r = !use ? 2 : update ? 3 : g->Alex_C_T_capture_id == 0 ? 4 : 0;
        if (reason == 0) {
            reason = r;   // the first subgraph that is not ready names the reason
        }
    }
    st.prep_key = { n > 0 ? st.prep_keys[0] : nullptr, n };
    if (reason != 0) {
        PASCAL_SKIPPED("0219", reason == 2 ? "a subgraph runs without a CUDA graph" : reason == 3 ? "a subgraph is captured again" :
                "a subgraph has no capture yet");
        return reason;
    }
    auto it = st.outer.find(st.prep_key);
    if (it != st.outer.end() && it->second.failed) {
        PASCAL_SKIPPED("0219", "the token capture failed before");
        return 5;
    }
    if (it != st.outer.end() && it->second.exec != nullptr && it->second.keys == st.prep_keys && it->second.ids == st.prep_ids) {
        return 0;
    }
    return 1;
}

static void Alex_C_T_tg_launch_exec(ggml_backend_cuda_context * ctx, Alex_C_T_tg_outer & o) {
    o.used = ggml_time_us();
    Alex_C_T_optime_begin(ctx, -1);
    CUDA_CHECK(cudaGraphLaunch(o.exec, ctx->stream()));
    Alex_C_T_optime_end(ctx, true);
    PASCAL_FIRED("0219");
}

static void ggml_backend_cuda_alex_c_t_tg_launch(ggml_backend_t backend) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    Alex_C_T_tg_state & st = Alex_C_T_tg_get(ctx);
    Alex_C_T_tg_clear_pending(ctx, st);
    Alex_C_T_tg_launch_exec(ctx, st.outer.at(st.prep_key));
}

// after prepare returned 1: the subgraph computes and AllReduce halves that follow on this device are captured, not run
static void ggml_backend_cuda_alex_c_t_tg_capture_begin(ggml_backend_t backend) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    Alex_C_T_tg_state & st = Alex_C_T_tg_get(ctx);
    Alex_C_T_tg_clear_pending(ctx, st);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }
    CUDA_CHECK(cudaStreamBeginCapture(ctx->stream(), cudaStreamCaptureModeRelaxed));
    st.capturing = true;
}

// ends the capture and launches the token graph; false: nothing ran, the caller runs the subgraphs as before
static bool ggml_backend_cuda_alex_c_t_tg_capture_end(ggml_backend_t backend) {
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    Alex_C_T_tg_state & st = Alex_C_T_tg_get(ctx);
    st.capturing = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t err = cudaStreamEndCapture(ctx->stream(), &graph);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }
    if (st.outer.size() >= 16 && st.outer.find(st.prep_key) == st.outer.end()) {
        auto oldest = st.outer.begin();
        for (auto it = st.outer.begin(); it != st.outer.end(); ++it) {
            if (it->second.used < oldest->second.used) {
                oldest = it;
            }
        }
        if (oldest->second.exec != nullptr) {
            CUDA_CHECK(cudaGraphExecDestroy(oldest->second.exec));
        }
        st.outer.erase(oldest);
    }
    Alex_C_T_tg_outer & o = st.outer[st.prep_key];
    if (o.exec != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy(o.exec));
        o.exec = nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    if (err != cudaSuccess || graph == nullptr || cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        if (graph != nullptr) {
            (void) cudaGraphDestroy(graph);
        }
        o.failed = true;
        GGML_LOG_WARN("%s: CUDA%d: token graph capture failed (%s), this sequence keeps one CUDA graph per subgraph\n", __func__,
                ctx->device, cudaGetErrorString(err));
        return false;
    }
    CUDA_CHECK(cudaGraphDestroy(graph));
    o.exec = exec;
    o.keys = st.prep_keys;
    o.ids  = st.prep_ids;
    // a line for every sequence captured for the first time (a warning, so llama-server prints it at its default
    // verbosity); captures of a known sequence again (its subgraphs were captured again) are counted by the meta backend
    if (o.n_captures++ == 0) {
        GGML_LOG_WARN("%s: CUDA%d: token graph %llu captured: %d subgraphs, %d nodes; later tokens of this shape run as one CUDA graph\n",
                __func__, ctx->device, (unsigned long long) ++st.n_sequences, (int) st.prep_keys.size(), st.prep_nodes);
    }
    Alex_C_T_tg_launch_exec(ctx, o);
    return true;
}
