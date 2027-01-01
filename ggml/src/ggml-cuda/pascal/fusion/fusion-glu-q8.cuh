// GLU fused into the Q8_1 activation quantization of its MMQ consumer.
// Alex_C.T Pascal fork, D5 category "fusion". Fragment of ggml/src/ggml-cuda/fusion.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/fusion.md.
    // fuse a GLU into the Q8_1 activation quantization of the MMQ matmul consuming it (a few
    // nodes ahead after stream reordering); skip if any node between them overlaps its output.
    if (node->op == GGML_OP_GLU && cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_tensor * glu = cgraph->nodes[i];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int j_end = std::min(i + 8, cgraph->n_nodes);
        for (int j = i + 1; j < j_end; ++j) {
            ggml_tensor * dst = cgraph->nodes[j];
            if (dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            if (dst->src[1] != glu || ggml_is_empty(dst) || ggml_get_src_scale(dst, 0) != nullptr) {
                continue;
            }
            int idxs[2] = { i, j };
            const ggml_op ops[2] = { GGML_OP_GLU, dst->op };
            int out_nodes[1] = { j };
            if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 2, ops, out_nodes, 1) ||
                !ggml_cuda_should_fuse_glu_mmq(glu, dst, cc)) {
                break;
            }

            bool output_safe = true;
            for (int k = i + 1; k < j && output_safe; ++k) {
                output_safe = !ggml_cuda_tensors_overlap(dst, cgraph->nodes[k]);
                for (int s = 0; s < GGML_MAX_SRC && output_safe; ++s) {
                    const ggml_tensor * src = cgraph->nodes[k]->src[s];
                    output_safe = src == nullptr || !ggml_cuda_tensors_overlap(dst, src);
                }
                // Do not read weight or ids before an intervening write, including aliases.
                if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
                    for (const ggml_tensor * src : { dst->src[0], dst->src[2] }) {
                        if (src && ggml_cuda_tensors_overlap(src, cgraph->nodes[k])) {
                            output_safe = false;
                        }
                    }
                }
            }
            if (output_safe) {
                ggml_cuda_mul_mat_q(*cuda_ctx, dst->src[0], glu, dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr, dst, nullptr, true);
                nodes_fused[i] = true;
                nodes_fused[j] = true;
            }
            break;
        }
    }

    if (ggml_cuda_gdn_fuse_enabled() && node->op == GGML_OP_GET_ROWS) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_hist(cuda_ctx, cgraph, i)) {
            PASCAL_FIRED("upstream-33868");
            return n;
        }
    }

    if (ggml_cuda_gdn_fuse_enabled() && (node->op == GGML_OP_CONCAT || ggml_cuda_is_cast(node))) {
        if (int n = ggml_cuda_try_fuse_ssm_conv_state(cuda_ctx, cgraph, i)) {
            PASCAL_FIRED("upstream-33868");
            return n;
        }
    }

    if (ggml_cuda_gdn_fuse_enabled() && node->op == GGML_OP_RMS_NORM) {
        if (int n = ggml_cuda_try_fuse_gdn_prologue(cuda_ctx, cgraph, i)) {
            PASCAL_FIRED("upstream-33868");
            return n;
        }
    }

