// plan cache: least recently used plan rebuilt in place.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
        // evict the least recently used plan and build into it; the subgraph cgraphs are
        // owned by the plan so cached plans survive later rebuilds
        auto subgraph_n_nodes = [&](size_t i) -> size_t {
            const auto & cfg = backend_ctx->backend_configs[0].cgraphs;
            return (i + 1 < n_subgraphs ? cfg[i + 1].offset : cgraph->n_nodes) - cfg[i].offset;
        };
        if (plan == nullptr && plan_reuse != nullptr) {
            plan = plan_reuse; // 0185
        }
        if (plan == nullptr) {
            plan = &backend_ctx->plans[0];
            for (auto & p : backend_ctx->plans) {
                if (p.uid == 0) {
                    plan = &p;
                    break;
                }
                if (p.last_used < plan->last_used) {
                    plan = &p;
                }
            }
        }
        plan->uid         = cgraph->uid;
        plan->gptr        = cgraph; // 0185
        plan->alloc_epoch = g_meta_alloc_epoch.load(std::memory_order_relaxed);
        plan->n_subgraphs = n_subgraphs;
        plan->buffers     = used_buffers;
        plan->node_fps.resize(cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            plan->node_fps[i] = ggml_backend_meta_shadow_fp::of(cgraph->nodes[i]);
        }
        {
            // recycle the evicted plan's storage when it is big enough; a fresh
            // multi-MB allocation per rebuild costs real time on this hot path
            // Alex_C_T: each subgraph gets room for its own nodes. Room for all nodes of the graph spread every one over large, mostly
            // empty hash tables (a prompt graph of Qwen4: 6845 nodes in about 200 subgraphs per device)
            size_t mem_size = ggml_graph_overhead();
            for (size_t i = 0; i < n_subgraphs; i++) {
                mem_size += n_backends*ggml_graph_overhead_custom(subgraph_n_nodes(i), false);
            }
            if (plan->ctx == nullptr || plan->ctx_size < mem_size) {
                const ggml_init_params params = {
                    /*.mem_size   =*/ mem_size,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                plan->ctx.reset(ggml_init(params));
                plan->ctx_size = mem_size;
            } else {
                ggml_reset(plan->ctx.get());
            }
        }
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i = 0; i < n_subgraphs; i++) {
                bcj.cgraphs[i].cgraph_main = ggml_new_graph_custom(plan->ctx.get(), subgraph_n_nodes(i), /*grads =*/ false);
            }
        }

