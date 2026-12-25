// 0236: kept allocation plans.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-alloc.c: included there (it uses the definitions above that point), not a standalone header. docs/backend/pascal/meta.md.

static void ggml_gallocr_kept_plan_free(struct kept_plan * plan) {
    free(plan->node_allocs);
    free(plan->leaf_allocs);
    free(plan->node_ops);
    free(plan->node_buffer_ids);
    free(plan->leaf_buffer_ids);
    free(plan->chunk_sizes);
    memset(plan, 0, sizeof(*plan));
}

static void * ggml_gallocr_dup(const void * src, size_t n, size_t size) {
    void * dst = malloc(MAX(n, 1)*size);
    GGML_ASSERT(dst != NULL);
    if (n > 0) {
        memcpy(dst, src, n*size);
    }
    return dst;
}

void ggml_gallocr_set_n_kept_max(ggml_gallocr_t galloc, int n_kept_max) {
    GGML_ASSERT(n_kept_max >= 0 && n_kept_max <= GGML_GALLOCR_MAX_KEPT_PLANS);
    for (int i = n_kept_max; i < galloc->n_kept; i++) {
        ggml_gallocr_kept_plan_free(&galloc->kept[i]);
    }
    galloc->n_kept     = MIN(galloc->n_kept, n_kept_max);
    galloc->n_kept_max = n_kept_max;
}

void ggml_gallocr_keep_plan(ggml_gallocr_t galloc, const struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    if (galloc->n_kept_max == 0) {
        return;
    }
    GGML_ASSERT(galloc->n_nodes == graph->n_nodes && galloc->n_leafs == graph->n_leafs);

    // the last reserve of a graph size wins, else drop the oldest plan
    int slot = 0;
    while (slot < galloc->n_kept && (galloc->kept[slot].n_nodes != graph->n_nodes || galloc->kept[slot].n_leafs != graph->n_leafs)) {
        slot++;
    }
    if (slot == galloc->n_kept_max) {
        slot = 0;
    }
    if (slot < galloc->n_kept) {
        ggml_gallocr_kept_plan_free(&galloc->kept[slot]);
        memmove(&galloc->kept[slot], &galloc->kept[slot + 1], (galloc->n_kept - slot - 1)*sizeof(galloc->kept[0]));
        galloc->n_kept--;
    }

    struct kept_plan * plan = &galloc->kept[galloc->n_kept++];
    plan->n_nodes         = graph->n_nodes;
    plan->n_leafs         = graph->n_leafs;
    plan->node_allocs     = ggml_gallocr_dup(galloc->node_allocs, graph->n_nodes, sizeof(plan->node_allocs[0]));
    plan->leaf_allocs     = ggml_gallocr_dup(galloc->leaf_allocs, graph->n_leafs, sizeof(plan->leaf_allocs[0]));
    plan->node_buffer_ids = ggml_gallocr_dup(node_buffer_ids,     graph->n_nodes, sizeof(plan->node_buffer_ids[0]));
    plan->leaf_buffer_ids = ggml_gallocr_dup(leaf_buffer_ids,     graph->n_leafs, sizeof(plan->leaf_buffer_ids[0]));

    plan->node_ops = malloc(MAX(graph->n_nodes, 1)*sizeof(plan->node_ops[0]));
    GGML_ASSERT(plan->node_ops != NULL);
    for (int i = 0; i < graph->n_nodes; i++) {
        plan->node_ops[i] = graph->nodes[i]->op;
    }

    plan->chunk_sizes = calloc((size_t) galloc->n_buffers*GGML_VBUFFER_MAX_CHUNKS, sizeof(plan->chunk_sizes[0]));
    GGML_ASSERT(plan->chunk_sizes != NULL);
    for (int i = 0; i < galloc->n_buffers; i++) {
        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
            plan->chunk_sizes[i*GGML_VBUFFER_MAX_CHUNKS + c] = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
        }
    }
}

// the tensor is allocated by the plan exactly when it needs memory, and it fits
static bool ggml_gallocr_kept_tensor_fits(ggml_gallocr_t galloc, struct ggml_tensor * t, const struct tensor_alloc * talloc) {
    const bool own = t != NULL && t->data == NULL && t->view_src == NULL;
    if (own != (talloc->buffer_id >= 0)) {
        return false;
    }
    return !own || ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], t) <= talloc->size_max;
}

static bool ggml_gallocr_kept_plan_fits(
        ggml_gallocr_t galloc, const struct kept_plan * plan, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    if (plan->n_nodes != graph->n_nodes || plan->n_leafs != graph->n_leafs) {
        return false;
    }
    // a later reserve can have replaced a buffer by one with other chunks
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] == NULL) {
            return false;
        }
        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
            if (plan->chunk_sizes[i*GGML_VBUFFER_MAX_CHUNKS + c] > ggml_vbuffer_chunk_size(galloc->buffers[i], c)) {
                return false;
            }
        }
    }
    for (int i = 0; i < graph->n_leafs; i++) {
        if (galloc->bufts[plan->leaf_buffer_ids[i]] != galloc->bufts[leaf_buffer_ids[i]] ||
                !ggml_gallocr_kept_tensor_fits(galloc, graph->leafs[i], &plan->leaf_allocs[i].leaf)) {
            return false;
        }
    }
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (plan->node_ops[i] != node->op || galloc->bufts[plan->node_buffer_ids[i]] != galloc->bufts[node_buffer_ids[i]] ||
                !ggml_gallocr_kept_tensor_fits(galloc, node, &plan->node_allocs[i].dst)) {
            return false;
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (!ggml_gallocr_kept_tensor_fits(galloc, node->src[j], &plan->node_allocs[i].src[j])) {
                return false;
            }
        }
    }
    return true;
}

bool ggml_gallocr_restore_plan(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    for (int k = 0; k < galloc->n_kept; k++) {
        const struct kept_plan * plan = &galloc->kept[k];
        if (!ggml_gallocr_kept_plan_fits(galloc, plan, graph, node_buffer_ids, leaf_buffer_ids)) {
            continue;
        }
        free(galloc->node_allocs);
        free(galloc->leaf_allocs);
        galloc->n_nodes     = plan->n_nodes;
        galloc->n_leafs     = plan->n_leafs;
        galloc->node_allocs = ggml_gallocr_dup(plan->node_allocs, plan->n_nodes, sizeof(plan->node_allocs[0]));
        galloc->leaf_allocs = ggml_gallocr_dup(plan->leaf_allocs, plan->n_leafs, sizeof(plan->leaf_allocs[0]));
        return true;
    }
    return false;
}
