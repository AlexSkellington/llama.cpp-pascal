#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <unordered_set>
#include <vector>

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor);

// try and fuse nodes starting at node i and return the number of nodes to skip
// nodes_fused: a fusion with a later consumer (GLU -> MMQ quantization) marks both nodes as done
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, std::vector<bool> & nodes_fused);

// local patch 0018: one Q8_1 activation for every MMVQ consumer of the same input inside a graph segment
extern thread_local std::unordered_set<const ggml_tensor *> lp0018_done; // nodes already computed early, this evaluation
bool lp0018_overlap(const ggml_tensor * a, const ggml_tensor * b);
bool lp0018_try_group(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);
