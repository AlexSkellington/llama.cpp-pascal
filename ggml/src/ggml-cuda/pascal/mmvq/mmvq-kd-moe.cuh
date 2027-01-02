// kd-moe: MoE MMVQ launch shape on sm_61.
// Alex_C.T Pascal fork, D5 category "mmvq". Fragment of ggml-cuda/mmvq.cu: included there at its old position (it
// uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/mmvq.md.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// local patch kd-moe (Pascal sm_61, P2000..P6000 decode experts): launch shape only -- rows per warp, grid order,
// IQ4_XS qs load width, register budget. Every row is still summed by the same lanes in the same order with the same
// warp butterfly, so results are bit-identical. Shapes: IQ4_XS K = 2048 (ffn_gate/up_exps), Q4_K K = 256
// (ffn_down_exps, 4 lane groups as before). GGML_CUDA_KD_MOE=0 disables; GGML_CUDA_KD_MOE_CFG=rpb,swap,w8,minb overrides.
// local patch pf-moe-rpb8 (PascalForge 02 MoE rpb 8): rpb 8 is compiled but never picked by default; try it with
// GGML_CUDA_KD_MOE_CFG=8,1,1,1 (IQ4_XS) or 8,1,0,1 (Q4_K). Same lanes, same order, same butterfly per row -> bit-identical.
struct kd_moe_cfg { int rpb; int swap; int w8; int minb; };
static kd_moe_cfg kd_moe_default(ggml_type type, int ncols_dst, int nsm) {
#ifdef KD_MOE_TABLE
    (void) nsm;
    return KD_MOE_TABLE(type, ncols_dst);
#else
    if (nsm >= 24) {
        // P6000 (30 SMs, 3 MB L2): expert-major (swap=0) wins across 2..4 tokens (-2.0%..-9.3%)
        if (ncols_dst == 2) {
            return type == GGML_TYPE_IQ4_XS ? kd_moe_cfg{2, 0, 0, 1} : kd_moe_cfg{4, 0, 0, 1};
        }
        if (ncols_dst == 3) {
            return type == GGML_TYPE_IQ4_XS ? kd_moe_cfg{4, 0, 1, 1} : kd_moe_cfg{4, 0, 0, 1};
        }
        if (ncols_dst >= 4 && ncols_dst <= 8) {
            return kd_moe_cfg{4, 0, type == GGML_TYPE_IQ4_XS ? 1 : 0, 1};
        }
        return kd_moe_cfg{0, 0, 0, 0};
    }
    // P5000 (20 SMs) down to P2000 (8 SMs): keep P5000 winners; IQ4_XS 2-tok wins with swap=0 (-1.1%)
    if (ncols_dst == 2) {
        return type == GGML_TYPE_IQ4_XS ? kd_moe_cfg{4, 0, 1, 1} : kd_moe_cfg{4, 1, 0, 1};
    }
    if (ncols_dst == 3) {
        return kd_moe_cfg{4, 1, 1, 1};
    }
    if (ncols_dst >= 4 && ncols_dst <= 8) {
        return kd_moe_cfg{4, 0, type == GGML_TYPE_IQ4_XS ? 1 : 0, 1};
    }
    return kd_moe_cfg{0, 0, 0, 0};
#endif
}

static kd_moe_cfg kd_moe_pick(ggml_type type, int ncols_dst, int nsm, bool down_iq4 = false) {
    static const int en = [] {
        const char * e = getenv("GGML_CUDA_KD_MOE");
        return pascal_mmvq_experts_enabled() && PASCAL_ON("kd-moe", !e || atoi(e) != 0);
    }();
    static const kd_moe_cfg ovr = [] {
        kd_moe_cfg c = {0, 0, 0, 0};
        const char * e = getenv("GGML_CUDA_KD_MOE_CFG");
        if (e) { sscanf(e, "%d,%d,%d,%d", &c.rpb, &c.swap, &c.w8, &c.minb); }
        return c;
    }();
    if (en == 0) {
        return {0, 0, 0, 0};
    }
    if (ovr.rpb > 0) {
        return ovr;
    }
    if (strcmp(pascal_mmvq_experts_mode(), "rpb8") == 0) {
        return {8, 1, type == GGML_TYPE_IQ4_XS ? 1 : 0, 1};
    }
    if (down_iq4) {
        // IQ4_XS K=256 (G=4, ffn_down_exps): row-major (swap=1) + 64-bit w8 loads
        return ncols_dst <= 3 ? kd_moe_cfg{2, 1, 1, 1} : kd_moe_cfg{4, 1, 1, 1};
    }
    return kd_moe_default(type, ncols_dst, nsm);
}

template <ggml_type type, int G>
static bool kd_moe_launch_g(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream, const kd_moe_cfg c) {
    if (c.rpb <= 0 || nrows_x % (c.rpb*G) != 0) {
        return false;
    }
    constexpr int bl = get_mmvq_mmid_max_batch_pascal_older(type);
    const uint32_t nrb = nrows_x / (c.rpb*G);
    const dim3 bn = c.swap ? dim3(nchannels_dst, nrb) : dim3(nrb, nchannels_dst);
    const dim3 bd(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params lp = ggml_cuda_kernel_launch_params(bn, bd, 0, stream);
    bool done = false;
    const auto go = [&](auto rpb_t, auto kd_t, auto minb_t) {
        constexpr int RPB = decltype(rpb_t)::value, KD = decltype(kd_t)::value, MB = decltype(minb_t)::value;
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, RPB, false, GGML_TYPE_F32, G, bl, KD, MB>, lp,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride);
        done = true;
        PASCAL_FIRED("kd-moe");
        PASCAL_FIRED_MODE("mmvq-experts", c.rpb == 8 ? "rpb8" : "auto");
    };
    const int kd = (c.swap ? 1 : 0) | (c.w8 && type == GGML_TYPE_IQ4_XS ? 2 : 0);
    const auto by_minb = [&](auto rpb_t, auto kd_t) {
        if (c.minb > 1 && ncols_dst <= 4) { go(rpb_t, kd_t, std::integral_constant<int, 8>{}); } else { go(rpb_t, kd_t, std::integral_constant<int, 1>{}); }
    };
    const auto by_kd = [&](auto rpb_t) {
        switch (kd) {
            case 0: by_minb(rpb_t, std::integral_constant<int, 0>{}); break;
            case 1: by_minb(rpb_t, std::integral_constant<int, 1>{}); break;
            case 2: if constexpr (type == GGML_TYPE_IQ4_XS) { by_minb(rpb_t, std::integral_constant<int, 2>{}); } break;
            case 3: if constexpr (type == GGML_TYPE_IQ4_XS) { by_minb(rpb_t, std::integral_constant<int, 3>{}); } break;
        }
    };
    switch (c.rpb) {
        case 1: by_kd(std::integral_constant<int, 1>{}); break;
        case 2: by_kd(std::integral_constant<int, 2>{}); break;
        case 4: by_kd(std::integral_constant<int, 4>{}); break;
        case 8: by_kd(std::integral_constant<int, 8>{}); break; // local patch pf-moe-rpb8: opt-in only (GGML_CUDA_KD_MOE_CFG=8,...)
        default: break;
    }
    return done;
}

template <ggml_type type>
static bool kd_moe_try(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {
    const int dev = ggml_cuda_get_device();
    const auto & dev_info = ggml_cuda_info().devices[dev];
    if (ncols_dst < 1 || ncols_dst > 8 || warp_size != 32 || dev_info.cc != GGML_CUDA_CC_DP4A) {
        return false;
    }
    if constexpr (type == GGML_TYPE_IQ4_XS) {
        if (ncols_x == 2048) {
            return kd_moe_launch_g<type, 1>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, warp_size, nchannels_dst, stream,
                kd_moe_pick(type, ncols_dst, dev_info.nsm));
        }
        if (ncols_x == 256) {
            return kd_moe_launch_g<type, 4>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, warp_size, nchannels_dst, stream,
                kd_moe_pick(type, ncols_dst, dev_info.nsm, true));
        }
        return false;
    }
    if constexpr (type == GGML_TYPE_Q4_K) {
        if (ncols_x == 256) {
            return kd_moe_launch_g<type, 4>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_stride, warp_size, nchannels_dst, stream,
                kd_moe_pick(type, ncols_dst, dev_info.nsm));
        }
        return false;
    }
    return false;
}
#endif
