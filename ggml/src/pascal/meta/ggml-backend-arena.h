// 0188: scheduler side of the shared compute arena.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
// local patch 0188: shared compute arena
void ggml_backend_sched_arena_fit(ggml_backend_sched_t sched, ggml_gallocr_t arena) {
    GGML_ASSERT(sched && arena);
    ggml_gallocr_arena_fit(arena, sched->galloc);
}

bool ggml_backend_sched_reserve_arena(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, ggml_gallocr_t arena) {
    GGML_ASSERT(sched && arena);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    // plan first without allocating: a failed device allocation can abort (meta backend), so a graph that does not fit
    // into the arena must not fall back to buffers of its own here
    ggml_gallocr_set_arena(sched->galloc, arena);
    std::vector<size_t> sizes(sched->n_backends, 0);
    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes.data());
    bool fits = true;
    for (int b = 0; b < sched->n_backends; b++) {
        fits = fits && ggml_gallocr_is_borrowed(sched->galloc, b);
    }
    if (!fits) {
        ggml_gallocr_set_arena(sched->galloc, NULL);
        ggml_backend_sched_reset(sched);
        return false;
    }

    // the same plan again: every buffer stays the arena buffer, nothing is allocated
    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        return false;
    }
    for (int b = 0; b < sched->n_backends; b++) {
        GGML_ASSERT(ggml_gallocr_is_borrowed(sched->galloc, b));
    }

    ggml_backend_sched_reset(sched);

    return true;
}

bool ggml_backend_sched_buffer_borrowed(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    return ggml_gallocr_is_borrowed(sched->galloc, backend_index);
}

