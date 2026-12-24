// matmul + GLU fusion chain in the graph evaluator.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/ggml-cuda.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
                if (lab_mmq_prefill_pack && node->op == GGML_OP_MUL_MAT && node->src[1]->ne[1] >= 128 &&
                        i + 2 < cgraph->n_nodes && !nodes_fused[i + 1] && !nodes_fused[i + 2] &&
                        stream_ctx.concurrent_events.empty()
#ifdef USE_CUDA_GRAPH
                        && (!use_cuda_graph || chunk_size <= 0 || i + 1 < chunk_end)
#endif
                    ) {
                    ggml_tensor * second = cgraph->nodes[i + 1];
                    ggml_tensor * glu = cgraph->nodes[i + 2];
                    // A matmul immediately followed by its GLU cannot start a second
                    // matmul fusion. First-node fusion already ran and declined above.
                    if (second->op == GGML_OP_MUL_MAT && glu->op == GGML_OP_GLU &&
                            ((glu->src[0] == node && glu->src[1] == second) ||
                             (glu->src[0] == second && glu->src[1] == node)) &&
                            !lp0018_done.count(second) && !lp0018_overlap(node, second) &&
                            !lp0018_overlap(node, node->src[1]) && !lp0018_overlap(second, node->src[1]) &&
                            !lp0018_overlap(node, second->src[0]) && !lp0018_overlap(second, node->src[0]) &&
                            lab_mmq_prefill_pair(*cuda_ctx, node, second)) {
                        ggml_cuda_dispatch_trace(cuda_ctx->device, dt_ev, i, node, "pack-pair");
                        ggml_cuda_dispatch_trace(cuda_ctx->device, dt_ev, i + 1, second, "pack-pair-2");
                        ++i;
                        continue;
                    }
                }
                if (lab_mmq_prefill_pack == 2 && node->op == GGML_OP_MUL_MAT &&
                        node->src[1]->ne[1] >= 128 && ggml_is_contiguous(node->src[1]) &&
                        stream_ctx.concurrent_events.empty() && !ggml_cuda_op_mul_mat_use_fwht(node)) {
                    int limit = std::min(i + 49, cgraph->n_nodes - 1);
#ifdef USE_CUDA_GRAPH
                    if (use_cuda_graph && chunk_size > 0) {
                        limit = std::min(limit, chunk_end);
                    }
#endif
                    for (int j = i + 2; j < limit; ++j) {
                        auto * second = cgraph->nodes[j];
                        if (second->op != GGML_OP_MUL_MAT || second->src[1] != node->src[1] ||
                                nodes_fused[j] || lp0018_done.count(second) ||
                                cgraph->nodes[j + 1]->op != GGML_OP_RESHAPE ||
                                cgraph->nodes[j + 1]->src[0] != second ||
                                ggml_cuda_op_mul_mat_use_fwht(second) ||
                                lp0018_overlap(second, node->src[1]) ||
                                lp0018_overlap(second, second->src[0])) {
                            continue;
                        }
                        bool safe = true;
                        for (int k = i; k < j && safe; ++k) {
                            const auto * middle = cgraph->nodes[k];
                            if (ggml_cuda_is_view_or_noop(middle)) {
                                continue;
                            }
                            safe = !lp0018_overlap(second, middle) &&
                                   !lp0018_overlap(second->src[0], middle) &&
                                   !lp0018_overlap(second->src[1], middle);
                            for (const auto * arg : middle->src) {
                                safe = safe && !lp0018_overlap(second, arg);
                            }
                        }
                        // The existing first-node fusion already declined. For
                        // this plain second matmul a direct reshape consumer
                        // excludes the matmul fusion patterns on this source base.
                        if (safe && lab_mmq_prefill_pair(*cuda_ctx, node, second)) {
                            nodes_fused[j] = true;
                            nodes_fused[i] = true;
                            break;
                        }
                    }
                    if (nodes_fused[i]) {
                        ggml_cuda_dispatch_trace(cuda_ctx->device, dt_ev, i, node, "pack-pair-far");
                        continue;
                    }
                }
                // local patch kt-prefill r3 (sm_61, GGML_CUDA_KTP_MOE_PAIR=0 disables): a MoE up/gate MUL_MAT_ID pair with the
                // same input and ids at batch >= 128 builds the expert routing tables and the Q8_1 input once. Both
                // matmuls run unchanged in graph order on the same data, so the outputs are bit-identical.
                if (node->op == GGML_OP_MUL_MAT_ID && i + 1 < cgraph->n_nodes && !nodes_fused[i + 1] &&
                        stream_ctx.concurrent_events.empty() && ktp_moe_pair_ok(*cuda_ctx, node, cgraph->nodes[i + 1])
#ifdef USE_CUDA_GRAPH
                        && (!use_cuda_graph || chunk_size <= 0 || i + 1 < chunk_end)
#endif
                    ) {
                    lp0077_moe_seen.store(1, std::memory_order_relaxed);   // local patch 0077, as in ggml_cuda_compute_forward
                    ktp_mmq_moe_pair(*cuda_ctx, node, cgraph->nodes[i + 1]);
                    ggml_cuda_dispatch_trace(cuda_ctx->device, dt_ev, i, node, "moe-pair");
                    ggml_cuda_dispatch_trace(cuda_ctx->device, dt_ev, i + 1, cgraph->nodes[i + 1], "moe-pair-2");
                    ++i;
                    continue;
                }
                ggml_cuda_dispatch_trace(cuda_ctx->device, dt_ev, i, node, "run");
