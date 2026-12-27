// 0188: shared compute arena.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-alloc.c: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
// local patch 0188: shared compute arena

void ggml_gallocr_arena_fit(ggml_gallocr_t arena, ggml_gallocr_t galloc) {
    GGML_ASSERT(arena != galloc && arena->n_buffers == galloc->n_buffers);
    for (int i = 0; i < arena->n_buffers; i++) {
        GGML_ASSERT(arena->bufts[i] == galloc->bufts[i]);
        bool alias = false;
        for (int j = 0; j < i; j++) {
            alias = alias || arena->buf_tallocs[j] == arena->buf_tallocs[i];
        }
        if (alias) {
            continue;
        }
        GGML_ASSERT(arena->buffers[i] == NULL && "the arena is already allocated");
        struct ggml_dyn_tallocr * a = arena->buf_tallocs[i];
        struct ggml_dyn_tallocr * g = galloc->buf_tallocs[i];
        for (int c = 0; c < g->n_chunks; c++) {
            if (c >= a->n_chunks) {
                const int c_new = ggml_dyn_tallocr_new_chunk(a, 0);
                GGML_ASSERT(c_new == c);
            }
            a->chunks[c]->max_size = MAX(a->chunks[c]->max_size, g->chunks[c]->max_size);
        }
    }
}

void ggml_gallocr_arena_size(ggml_gallocr_t arena, size_t * sizes) {
    for (int i = 0; i < arena->n_buffers; i++) {
        sizes[i] = 0;
        bool alias = false;
        for (int j = 0; j < i; j++) {
            alias = alias || arena->buf_tallocs[j] == arena->buf_tallocs[i];
        }
        if (alias) {
            continue;
        }
        if (arena->buffers[i] != NULL) {
            sizes[i] = ggml_vbuffer_size(arena->buffers[i]);
            continue;
        }
        for (int c = 0; c < arena->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += ggml_dyn_tallocr_max_size(arena->buf_tallocs[i], c);
        }
    }
}

bool ggml_gallocr_arena_alloc(ggml_gallocr_t arena) {
    for (int i = 0; i < arena->n_buffers; i++) {
        int alias = -1;
        for (int j = 0; j < i && alias < 0; j++) {
            if (arena->buf_tallocs[j] == arena->buf_tallocs[i]) {
                alias = j;
            }
        }
        if (alias >= 0) {
            arena->buffers[i] = arena->buffers[alias];
            continue;
        }
        GGML_ASSERT(arena->buffers[i] == NULL && "the arena is already allocated");
        arena->buffers[i] = ggml_vbuffer_alloc(arena->bufts[i], arena->buf_tallocs[i], NULL, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        if (arena->buffers[i] == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate the %s arena buffer\n", __func__, ggml_backend_buft_name(arena->bufts[i]));
            return false;
        }
    }
    return true;
}

void ggml_gallocr_set_arena(ggml_gallocr_t galloc, ggml_gallocr_t arena) {
    GGML_ASSERT(arena != galloc);
    if (arena != NULL) {
        GGML_ASSERT(arena->n_buffers == galloc->n_buffers && arena->arena == NULL);
        for (int i = 0; i < galloc->n_buffers; i++) {
            GGML_ASSERT(arena->bufts[i] == galloc->bufts[i]);
        }
    }
    // a buffer that leaves the arena is dropped: reserve galloc again before its next alloc_graph
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buf_borrowed[i] && (arena == NULL || galloc->buffers[i] != arena->buffers[i])) {
            galloc->buffers[i]      = NULL;
            galloc->buf_borrowed[i] = false;
            galloc->pool->gen++;
        }
    }
    galloc->arena = arena;
}

bool ggml_gallocr_is_borrowed(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);
    return galloc->buf_borrowed[buffer_id];
}

