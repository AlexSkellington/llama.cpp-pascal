// lane groups: whole K in one pass of one group.
// Alex_C.T Pascal fork, D5 category "mmvq". Fragment of ggml/src/ggml-cuda/mmvq.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/mmvq.md.
    if constexpr (kt_listed(type)) { // local patch kt: per-shape launch shape on sm_61 (dense, 1..5 columns, no MoE ids)
        if (!has_ids && fusion.shared_up == nullptr && table_id == MMVQ_PARAMETERS_GENERIC && GGML_CUDA_CC_IS_NVIDIA(cc) &&
                cc == GGML_CUDA_CC_DP4A && ncols_dst >= 1 && ncols_dst <= 8 && kt_on()) {
            const int nsm = ggml_cuda_info().devices[device].nsm;
            const kt_shape ks = kt_pick(type, ncols_dst, blocks_per_row_x, nrows_x, nsm);
            if (ks.nw > 0) {
                const bool kt_fused = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                                      fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
                const auto go1 = [&](auto c_tag, auto nw_tag, auto rpb_tag, auto g_tag) -> bool {
                    constexpr int C   = decltype(c_tag)::value;
                    constexpr int NW  = decltype(nw_tag)::value;
                    constexpr int RPB = decltype(rpb_tag)::value;
                    constexpr int G   = decltype(g_tag)::value;
                    if constexpr (kt_compiled(type, C, NW, RPB, G)) {
                        // lane groups: whole K in one pass of one group, no fusion, no partial last block
                        if (ncols_dst == C && ks.nw == NW && ks.rpb == RPB && ks.g == G &&
                                (G == 1 || (!kt_fused && blocks_per_row_x*(qi/vdr) <= warp_size/G && nrows_x % (RPB*G) == 0))) {
                            const dim3 bn((nrows_x + RPB*G - 1) / (RPB*G), nchannels_dst, nsamples_dst);
                            const dim3 bd(warp_size, NW, 1);
                            mul_mat_vec_q_switch_fusion<type, C, false, false, NW, RPB, G>(vx, vy, ids, fusion, dst, type_dst, ncols_x, nrows_dst, nchannels_y_fd,
                                stride_row_x, stride_col_y, stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                                sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, bn, bd, 0, ids_stride, stream);
                            return true;
                        }
                    }
                    return false;
                };
                const auto go = [&](auto c_tag, auto nw_tag, auto rpb_tag) -> bool {
                    return go1(c_tag, nw_tag, rpb_tag, std::integral_constant<int, 1>{}) ||
                           go1(c_tag, nw_tag, rpb_tag, std::integral_constant<int, 2>{}) ||
                           go1(c_tag, nw_tag, rpb_tag, std::integral_constant<int, 4>{}); // kd-kt: 4 groups of 8 lanes
                };
                using I1 = std::integral_constant<int, 1>; using I2 = std::integral_constant<int, 2>;
                using I3 = std::integral_constant<int, 3>; using I4 = std::integral_constant<int, 4>;
                using I5 = std::integral_constant<int, 5>; using I6 = std::integral_constant<int, 6>;
                using I7 = std::integral_constant<int, 7>; using I8 = std::integral_constant<int, 8>;
                const auto go_rpb = [&](auto c_tag, auto nw_tag) {
                    return go(c_tag, nw_tag, I1{}) || go(c_tag, nw_tag, I2{}) || go(c_tag, nw_tag, I4{}) || go(c_tag, nw_tag, I8{});
                };
                const auto go_nw = [&](auto c_tag) {
                    return go_rpb(c_tag, I1{}) || go_rpb(c_tag, I2{}) || go_rpb(c_tag, I4{}) || go_rpb(c_tag, I8{});
                };
                if (go_nw(I1{}) || go_nw(I2{}) || go_nw(I3{}) || go_nw(I4{}) || go_nw(I5{}) || go_nw(I6{}) || go_nw(I7{}) || go_nw(I8{})) {
                    return;
                }
            }
        }
    }
