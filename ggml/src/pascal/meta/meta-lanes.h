// 0090: lanes wait for the other lane's last reader or writer.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
    plan->last_used = ++backend_ctx->plan_tick;

    const size_t n_subgraphs_exec = plan->n_subgraphs;

    // local patch 0090: lanes. A subgraph waits on each device for the subgraphs of the other lane that last read or
    // wrote the state tensors it reads or writes (KV cache, recurrent state), whichever graph and subgraph index that
    // was. The AllReduce after a subgraph is not waited for, it overlaps with the compute of the other lane. An event
    // that the other lane recorded again since is later in its stream, so waiting for it waits for at least as much.
    ggml_backend_meta_context * lane_other = nullptr;
    if (backend_ctx->lanes) {
        if (plan->lane_touch.size() != n_subgraphs_exec) {
            auto state_root = [](const ggml_tensor * t) -> const ggml_tensor * {
                while (t->view_src != nullptr) {
                    t = t->view_src;
                }
                if (t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
                    return nullptr;
                }
                const enum ggml_backend_buffer_usage usage = ggml_backend_buffer_get_usage(t->buffer);
                return usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS || usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE ? nullptr : t;
            };
            plan->lane_touch.assign(n_subgraphs_exec, {});
            const auto & cfg = backend_ctx->backend_configs[0].cgraphs;
            for (size_t i_graph = 0; i_graph < n_subgraphs_exec; i_graph++) {
                auto & touch = plan->lane_touch[i_graph];
                const int i_start_g = cfg[i_graph].offset;
                const int i_stop_g  = i_graph + 1 < n_subgraphs_exec ? cfg[i_graph + 1].offset : cgraph->n_nodes;
                for (int i_node = i_start_g; i_node < i_stop_g; i_node++) {
                    const ggml_tensor * node = cgraph->nodes[i_node];
                    if (const ggml_tensor * root = state_root(node)) {
                        touch.push_back(root);
                    }
                    for (int k = 0; k < GGML_MAX_SRC; k++) {
                        if (node->src[k] != nullptr) {
                            if (const ggml_tensor * root = state_root(node->src[k])) {
                                touch.push_back(root);
                            }
                        }
                    }
                }
                std::sort(touch.begin(), touch.end());
                touch.erase(std::unique(touch.begin(), touch.end()), touch.end());
            }
        }
        lane_other = backend_ctx->lanes->ctx[0] == backend_ctx ? backend_ctx->lanes->ctx[1] : backend_ctx->lanes->ctx[0];
        while (backend_ctx->lane_events.size() < n_subgraphs_exec) {
            std::vector<ggml_backend_event_t> events(n_backends);
            for (size_t j = 0; j < n_backends; j++) {
                events[j] = ggml_backend_event_new(ggml_backend_get_device(backend_ctx->backend_configs[j].backend));
                GGML_ASSERT(events[j] != nullptr);
            }
            backend_ctx->lane_events.push_back(std::move(events));
        }
    }
    std::vector<size_t> lane_waits;

