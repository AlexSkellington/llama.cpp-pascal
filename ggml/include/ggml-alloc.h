#pragma once

#include "ggml.h"

#ifdef  __cplusplus
extern "C" {
#endif

typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
typedef struct      ggml_backend_buffer * ggml_backend_buffer_t;
typedef struct             ggml_backend * ggml_backend_t;

// Tensor allocator
struct ggml_tallocr {
    ggml_backend_buffer_t buffer;
    void * base;
    size_t alignment;
    size_t offset;
};

GGML_API struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer);
GGML_API enum ggml_status    ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor);

// Graph allocator
/*
  Example usage:
    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());

    // optional: create a worst-case graph and reserve the buffers to avoid reallocations
    ggml_gallocr_reserve(galloc, build_graph(max_batch));

    // allocate the graph
    struct ggml_cgraph * graph = build_graph(batch);
    ggml_gallocr_alloc_graph(galloc, graph);

    printf("compute buffer size: %zu bytes\n", ggml_gallocr_get_buffer_size(galloc, 0));

    // evaluate the graph
    ggml_backend_graph_compute(backend, graph);
*/

// special tensor flags for use with the graph allocator:
//   ggml_set_input(): all input tensors are allocated at the beginning of the graph in non-overlapping addresses
//   ggml_set_output(): output tensors are never freed and never overwritten

typedef struct ggml_gallocr * ggml_gallocr_t;

GGML_API ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft);
GGML_API ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs);
GGML_API void           ggml_gallocr_free(ggml_gallocr_t galloc);

// pre-allocate buffers from a measure graph - does not allocate or modify the graph
// call with a worst-case graph to avoid buffer reallocations
// not strictly required for single buffer usage: ggml_gallocr_alloc_graph will reallocate the buffers automatically if needed
// returns false if the buffer allocation failed
// ggml_gallocr_resrve_n_size writes the buffer sizes per galloc buffer that would be allocated by ggml_gallocr_reserve_n to sizes
GGML_API bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph * graph);
GGML_API void ggml_gallocr_reserve_n_size(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids,
    size_t * sizes);
GGML_API bool ggml_gallocr_reserve_n(
    ggml_gallocr_t galloc,
    struct ggml_cgraph * graph,
    const int * node_buffer_ids,
    const int * leaf_buffer_ids);

// automatic reallocation if the topology changes when using a single buffer
// returns false if using multiple buffers and a re-allocation is needed (call ggml_gallocr_reserve_n first to set the node buffers)
GGML_API bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph);

GGML_API size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id);

// local patch 0188: shared compute arena
// An arena is a gallocr (same buffer types) that only holds buffers. Allocators whose graphs never compute at the same
// time can use the arena buffers instead of buffers of their own: each keeps its own plan (offsets) into them.
// The arena must outlive every use of the allocators that borrow from it; an allocator never frees or reallocates a
// borrowed buffer. A reserve whose plan does not fit into the arena buffer uses a buffer of its own again.
// ggml_gallocr_arena_fit:   grow the planned arena sizes to hold the last reserve (or reserve_n_size) of galloc, no allocation
// ggml_gallocr_arena_size:  planned (or allocated) bytes per arena buffer, 0 for a buffer type seen before
// ggml_gallocr_arena_alloc: allocate the arena buffers at the planned sizes, once; returns false on failure
// ggml_gallocr_set_arena:   later reserves of galloc use the arena buffers when the plan fits (NULL = stop, drop the borrowed buffers)
// ggml_gallocr_is_borrowed: buffer buffer_id of galloc is an arena buffer
GGML_API void ggml_gallocr_arena_fit  (ggml_gallocr_t arena, ggml_gallocr_t galloc);
GGML_API void ggml_gallocr_arena_size (ggml_gallocr_t arena, size_t * sizes);
GGML_API bool ggml_gallocr_arena_alloc(ggml_gallocr_t arena);
GGML_API void ggml_gallocr_set_arena  (ggml_gallocr_t galloc, ggml_gallocr_t arena);
GGML_API bool ggml_gallocr_is_borrowed(ggml_gallocr_t galloc, int buffer_id);

// local patch 0236: keep reserved plans
// An allocator has one plan (the offsets of one graph). A graph with other nodes replaces it by a plan at its own sizes,
// and the worst-case plan of the last reserve is lost. A kept plan can be used again without a new one.
// ggml_gallocr_set_n_kept_max: number of plans to keep, one per graph size (0 = off, the default)
// ggml_gallocr_keep_plan:      keep the plan that ggml_gallocr_reserve_n just made for this graph
// ggml_gallocr_restore_plan:   use a kept plan that fits the graph and the current buffers, returns false if there is none
GGML_API void ggml_gallocr_set_n_kept_max(ggml_gallocr_t galloc, int n_kept_max);
GGML_API void ggml_gallocr_keep_plan     (ggml_gallocr_t galloc, const struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids);
GGML_API bool ggml_gallocr_restore_plan  (ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids);

// create an allocator that allocates its graphs in the buffers of parent, the buffers grow to fit the graphs of the parent and of all its children
// and are freed with the last of these allocators
// graphs of allocators that share buffers must not be computed at the same time, the caller orders them
GGML_API ggml_gallocr_t ggml_gallocr_new_child(ggml_gallocr_t parent);

// false if not allocated yet, or if an allocator that uses the same buffers reallocated them (or reset them, when the reset frees tensor state) since
GGML_API bool ggml_gallocr_can_reuse(ggml_gallocr_t galloc);

// Utils
// Create a buffer and allocate all the tensors in a ggml_context

// returns the size of the buffer that would be allocated by ggml_backend_alloc_ctx_tensors_from_buft. returns 0 on failure
GGML_API size_t                       ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);
// returns NULL on failure or if all tensors in ctx are already allocated or zero-sized
GGML_API struct ggml_backend_buffer * ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft);
GGML_API struct ggml_backend_buffer * ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend);

#ifdef  __cplusplus
}
#endif
