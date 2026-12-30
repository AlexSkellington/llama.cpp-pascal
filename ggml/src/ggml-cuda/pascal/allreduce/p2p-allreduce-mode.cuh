// Mode selection and copy-engine transports for the two-GPU Pascal all-reduce.

static constexpr int64_t pascal_fp32_copy_chunk = 1 << 20;
static constexpr int64_t pascal_int8_pipeline_min = 1 << 18;

static void pascal_allreduce_select_mode(alexct_p2p_ar * c) {
    if (c->dev_ids.size() != 2 || c->dev_ids[0] == c->dev_ids[1] ||
            ggml_cuda_info().devices[c->dev_ids[0]].cc != GGML_CUDA_CC_DP4A ||
            ggml_cuda_info().devices[c->dev_ids[1]].cc != GGML_CUDA_CC_DP4A) {
        return;
    }

    const char * env = getenv("GGML_CUDA_PASCAL_ALLREDUCE");
    std::string_view value = env && *env ? env : "legacy";
    const auto separator = value.find(':');
    const auto name = value.substr(0, separator);
    const auto suffix = separator == std::string_view::npos ? "auto" : value.substr(separator + 1);

    pascal_ar_mode mode = pascal_ar_mode::legacy;
    const char * selected = "legacy";
    if (name == "off") {
        mode = pascal_ar_mode::off;
        selected = "off";
    } else if (name == "fp32") {
        mode = pascal_ar_mode::fp32;
        selected = "fp32";
    } else if (name == "int8") {
        mode = pascal_ar_mode::int8;
        selected = "int8";
    } else if (name == "int16") {
        mode = pascal_ar_mode::int16;
        selected = "int16";
    }
    const bool typed = mode == pascal_ar_mode::fp32 || mode == pascal_ar_mode::int8 || mode == pascal_ar_mode::int16;
    if ((!typed && separator != std::string_view::npos) || (mode == pascal_ar_mode::legacy && name != "legacy") ||
            (suffix != "auto" && suffix != "direct" && suffix != "copy")) {
        GGML_LOG_WARN("Pascal all-reduce: invalid mode or transport; using legacy selection\n");
        mode = pascal_ar_mode::legacy;
        selected = "legacy";
    } else if (suffix == "direct") {
        c->transport = pascal_ar_transport::direct;
    } else if (suffix == "copy") {
        c->transport = pascal_ar_transport::copy;
    }
    const char * policy = PASCAL_MODE("allreduce", selected);
    c->mode = std::strcmp(policy, "off") == 0 ? pascal_ar_mode::off : mode;
}

static void pascal_fp32_copy_init(alexct_p2p_ar * c) {
    if (!c->lp0029_ready || c->transport == pascal_ar_transport::direct) {
        return;
    }
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        if (cudaMalloc(&c->fp32_recv[r], pascal_fp32_copy_chunk*sizeof(float)) != cudaSuccess ||
                cudaEventCreateWithFlags(&c->fp32_copied[r], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&c->fp32_consumed[r], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            PASCAL_SKIPPED("allreduce", "fp32 copy resources unavailable");
            return;
        }
    }
    c->fp32_copy_ready = true;
}

static void pascal_int8_pipeline_init(alexct_p2p_ar * c) {
    if (!c->lp0091_on) {
        return;
    }
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        if (cudaStreamCreateWithFlags(&c->int8_copy_stream[r], cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            PASCAL_SKIPPED("allreduce", "int8 pipeline stream unavailable");
            return;
        }
        for (int k = 0; k < alexct_p2p_ar::int8_copy_chunks; ++k) {
            if (cudaEventCreateWithFlags(&c->int8_encoded[r][k], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&c->int8_copied[r][k], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                PASCAL_SKIPPED("allreduce", "int8 pipeline events unavailable");
                return;
            }
        }
    }
    c->int8_pipeline_ready = true;
}

void pascal_allreduce_init(alexct_p2p_ar * c) {
    pascal_allreduce_select_mode(c);
    if (c->mode == pascal_ar_mode::off) {
        return;
    }
    lp0029_init(c);
    if (c->mode == pascal_ar_mode::fp32) {
        pascal_fp32_copy_init(c);
        return;
    }
    lp0077_init(c);
    lp0091_init(c);
    if (c->mode == pascal_ar_mode::int8) {
        pascal_int8_pipeline_init(c);
    }
}

bool pascal_allreduce_direct_fp32(const alexct_p2p_ar * c, int64_t ne, bool small) {
    if (!c->lp0029_ready || c->mode == pascal_ar_mode::off || ne > c->lp0029_max) {
        return false;
    }
    if (c->mode == pascal_ar_mode::fp32) {
        return c->transport != pascal_ar_transport::copy;
    }
    return c->lp165_exact || small;
}

static __device__ __forceinline__ float alexct_p2p_fp32_add(float local, float remote, bool peer_first) {
    // Always add in rank order, including when one argument is a NaN.
    return peer_first ? __fadd_rn(remote, local) : __fadd_rn(local, remote);
}

template <bool vector>
static __global__ void alexct_p2p_fp32_combine(float * data, const float * peer, int n, bool peer_first) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    if constexpr (vector) {
        auto * dst = reinterpret_cast<float4 *>(data);
        const float4 a = dst[i];
        const float4 b = reinterpret_cast<const float4 *>(peer)[i];
        dst[i] = make_float4(alexct_p2p_fp32_add(a.x, b.x, peer_first), alexct_p2p_fp32_add(a.y, b.y, peer_first),
                             alexct_p2p_fp32_add(a.z, b.z, peer_first), alexct_p2p_fp32_add(a.w, b.w, peer_first));
    } else {
        data[i] = alexct_p2p_fp32_add(data[i], peer[i], peer_first);
    }
}

bool pascal_allreduce_copy_fp32(alexct_p2p_ar * c, ggml_tensor ** tensors, int64_t ne) {
    if (!c->fp32_copy_ready) {
        return false;
    }
    cudaStream_t compute[2];
    for (int r = 0; r < 2; ++r) {
        auto * ctx = static_cast<ggml_backend_cuda_context *>(c->backends[r]->context);
        ggml_cuda_set_device(c->dev_ids[r]);
        compute[r] = ctx->stream();
        if ((tensors[r]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            CUDA_CHECK(cudaMemsetAsync(tensors[r]->data, 0, ggml_nbytes(tensors[r]), compute[r]));
        }
    }

    for (int64_t start = 0; start < ne; start += pascal_fp32_copy_chunk) {
        const int count = int(std::min(ne - start, pascal_fp32_copy_chunk));
        for (int r = 0; r < 2; ++r) {
            ggml_cuda_set_device(c->dev_ids[r]);
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->fp32_consumed[1 - r], 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(c->fp32_recv[1 - r], c->dev_ids[1 - r],
                static_cast<const float *>(tensors[r]->data) + start, c->dev_ids[r],
                count*sizeof(float), compute[r]));
            CUDA_CHECK(cudaEventRecord(c->fp32_copied[r], compute[r]));
        }
        constexpr int threads = 256;
        for (int r = 0; r < 2; ++r) {
            ggml_cuda_set_device(c->dev_ids[r]);
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->fp32_copied[1 - r], 0));
            auto * out = static_cast<float *>(tensors[r]->data) + start;
            if (count % 4 == 0 && uintptr_t(out) % 16 == 0) {
                const int vectors = count/4;
                alexct_p2p_fp32_combine<true><<<(vectors + threads - 1)/threads, threads, 0, compute[r]>>>(
                    out, c->fp32_recv[r], vectors, r != 0);
            } else {
                alexct_p2p_fp32_combine<false><<<(count + threads - 1)/threads, threads, 0, compute[r]>>>(
                    out, c->fp32_recv[r], count, r != 0);
            }
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(c->fp32_consumed[r], compute[r]));
        }
    }
    PASCAL_FIRED_MODE("allreduce", "fp32");
    return true;
}

static void pascal_allreduce_copy_int8(alexct_p2p_ar * c, ggml_tensor ** tensors, int64_t ne, int mode) {
    if (!c->int8_pipeline_ready || ne < pascal_int8_pipeline_min) {
        lp0091_allreduce<false, true>(c, tensors, ne, mode);
        return;
    }
    cudaStream_t compute[2];
    for (int r = 0; r < 2; ++r) {
        auto * ctx = static_cast<ggml_backend_cuda_context *>(c->backends[r]->context);
        ggml_cuda_set_device(c->dev_ids[r]);
        compute[r] = ctx->stream();
        if ((tensors[r]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            CUDA_CHECK(cudaMemsetAsync(tensors[r]->data, 0, ggml_nbytes(tensors[r]), compute[r]));
        }
    }

    const int64_t cut = GGML_PAD(ne / 2, 512);
    const int64_t offset[] = {0, cut};
    const int64_t length[] = {cut, ne - cut};
    constexpr int threads = 256;
    for (int k = 0; k < alexct_p2p_ar::int8_copy_chunks; ++k) {
        const int64_t packets = length[k]/16;
        const int blocks = int(std::min<int64_t>((packets + threads - 1)/threads, 1024));
        for (int r = 0; r < 2; ++r) {
            ggml_cuda_set_device(c->dev_ids[r]);
            auto * payload = reinterpret_cast<int4 *>(c->lp0091_sq[r] + offset[k]);
            auto * scales = static_cast<float *>(c->lp0091_sd[r]) + offset[k]/16;
            auto * data = static_cast<const float *>(tensors[r]->data) + offset[k];
            lp0091_quant<false, true><<<blocks, threads, 0, compute[r]>>>(data, payload, scales, packets, mode);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(c->int8_encoded[r][k], compute[r]));

            const cudaStream_t dma = c->int8_copy_stream[r];
            const int peer = 1 - r;
            CUDA_CHECK(cudaStreamWaitEvent(dma, c->int8_encoded[r][k], 0));
            // The receive allocation is shared with the unchunked path. Both paths
            // publish completion to the same event before a later call can reuse it.
            CUDA_CHECK(cudaStreamWaitEvent(dma, c->lp0091_ev_done[peer], 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(c->lp0091_rq[peer] + offset[k], c->dev_ids[peer],
                payload, c->dev_ids[r], length[k], dma));
            CUDA_CHECK(cudaMemcpyPeerAsync(static_cast<float *>(c->lp0091_rd[peer]) + offset[k]/16, c->dev_ids[peer],
                scales, c->dev_ids[r], packets*sizeof(float), dma));
            CUDA_CHECK(cudaEventRecord(c->int8_copied[r][k], dma));
        }
    }

    for (int k = 0; k < alexct_p2p_ar::int8_copy_chunks; ++k) {
        const int64_t packets = length[k]/16;
        const int blocks = int(std::min<int64_t>((packets + threads - 1)/threads, 1024));
        for (int r = 0; r < 2; ++r) {
            ggml_cuda_set_device(c->dev_ids[r]);
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->int8_copied[r][k], 0));
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->int8_copied[1 - r][k], 0));
            lp0091_combine<false, true><<<blocks, threads, 0, compute[r]>>>(
                static_cast<float *>(tensors[r]->data) + offset[k],
                reinterpret_cast<const int4 *>(c->lp0091_sq[r] + offset[k]),
                static_cast<const float *>(c->lp0091_sd[r]) + offset[k]/16,
                reinterpret_cast<const int4 *>(c->lp0091_rq[r] + offset[k]),
                static_cast<const float *>(c->lp0091_rd[r]) + offset[k]/16, packets, mode);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        CUDA_CHECK(cudaEventRecord(c->lp0091_ev_done[r], compute[r]));
    }
}

static void pascal_allreduce_free_transports(alexct_p2p_ar * c) {
    for (int r = 0; r < 2 && r < int(c->dev_ids.size()); ++r) {
        if (!c->fp32_recv[r] && !c->fp32_copied[r] && !c->fp32_consumed[r] && !c->int8_copy_stream[r]) {
            continue;
        }
        ggml_cuda_set_device(c->dev_ids[r]);
        if (c->fp32_recv[r])     { (void) cudaFree(c->fp32_recv[r]); }
        if (c->fp32_copied[r])   { (void) cudaEventDestroy(c->fp32_copied[r]); }
        if (c->fp32_consumed[r]) { (void) cudaEventDestroy(c->fp32_consumed[r]); }
        for (int k = 0; k < alexct_p2p_ar::int8_copy_chunks; ++k) {
            if (c->int8_encoded[r][k])  { (void) cudaEventDestroy(c->int8_encoded[r][k]); }
            if (c->int8_copied[r][k])   { (void) cudaEventDestroy(c->int8_copied[r][k]); }
        }
        if (c->int8_copy_stream[r]) { (void) cudaStreamDestroy(c->int8_copy_stream[r]); }
    }
}
