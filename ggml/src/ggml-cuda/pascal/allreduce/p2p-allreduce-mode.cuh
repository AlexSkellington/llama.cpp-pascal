// Mode selection and copy-engine transports for the two-GPU Pascal all-reduce.

static constexpr int64_t pascal_fp32_copy_chunk = 1 << 20;
static constexpr int64_t pascal_copy_pipeline_min = 1 << 18;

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

static void pascal_copy_pipeline_init(alexct_p2p_ar * c) {
    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        if (cudaStreamCreateWithFlags(&c->copy_stream[r], cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            PASCAL_SKIPPED("allreduce", "copy pipeline stream unavailable");
            return;
        }
        for (int k = 0; k < alexct_p2p_ar::copy_chunks; ++k) {
            if (cudaEventCreateWithFlags(&c->copy_input_ready[r][k], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&c->copy_complete[r][k], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                PASCAL_SKIPPED("allreduce", "copy pipeline events unavailable");
                return;
            }
        }
    }
    c->copy_pipeline_ready = true;
}

void pascal_allreduce_init(alexct_p2p_ar * c) {
    pascal_allreduce_select_mode(c);
    if (c->mode == pascal_ar_mode::off) {
        return;
    }
    lp0029_init(c);
    if (c->mode == pascal_ar_mode::fp32) {
        pascal_fp32_copy_init(c);
        if (c->fp32_copy_ready) {
            pascal_copy_pipeline_init(c);
        }
        return;
    }
    lp0077_init(c);
    lp0091_init(c);
    if (c->lp0091_on && (c->mode == pascal_ar_mode::int8 || c->mode == pascal_ar_mode::int16)) {
        pascal_copy_pipeline_init(c);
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

static void pascal_allreduce_fp32_add(float * out, const float * recv, int count, int rank, cudaStream_t stream) {
    constexpr int threads = 256;
    if (count % 4 == 0 && uintptr_t(out) % 16 == 0) {
        const int vectors = count/4;
        alexct_p2p_fp32_combine<true><<<(vectors + threads - 1)/threads, threads, 0, stream>>>(
            out, recv, vectors, rank != 0);
    } else {
        alexct_p2p_fp32_combine<false><<<(count + threads - 1)/threads, threads, 0, stream>>>(
            out, recv, count, rank != 0);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void pascal_allreduce_fp32_pipeline(alexct_p2p_ar * c, ggml_tensor ** tensors,
        const cudaStream_t * compute, int64_t start, int count) {
    // Each chunk owns a disjoint span of the existing receive allocation.
    const int cut = GGML_PAD(count / 2, 4);
    const int offsets[] = {0, cut};
    const int lengths[] = {cut, count - cut};

    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        const int peer = 1 - r;
        const cudaStream_t dma = c->copy_stream[r];
        const auto * input = static_cast<const float *>(tensors[r]->data) + start;
        CUDA_CHECK(cudaEventRecord(c->copy_input_ready[r][0], compute[r]));
        CUDA_CHECK(cudaStreamWaitEvent(dma, c->copy_input_ready[r][0], 0));
        CUDA_CHECK(cudaStreamWaitEvent(dma, c->fp32_consumed[peer], 0));
        for (int k = 0; k < alexct_p2p_ar::copy_chunks; ++k) {
            CUDA_CHECK(cudaMemcpyPeerAsync(c->fp32_recv[peer] + offsets[k], c->dev_ids[peer],
                input + offsets[k], c->dev_ids[r], lengths[k]*sizeof(float), dma));
            CUDA_CHECK(cudaEventRecord(c->copy_complete[r][k], dma));
        }
    }

    for (int r = 0; r < 2; ++r) {
        ggml_cuda_set_device(c->dev_ids[r]);
        auto * out = static_cast<float *>(tensors[r]->data) + start;
        for (int k = 0; k < alexct_p2p_ar::copy_chunks; ++k) {
            // The local outgoing DMA must finish before the in-place add can overwrite its input.
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->copy_complete[r][k], 0));
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->copy_complete[1 - r][k], 0));
            pascal_allreduce_fp32_add(out + offsets[k], c->fp32_recv[r] + offsets[k], lengths[k], r, compute[r]);
        }
        CUDA_CHECK(cudaEventRecord(c->fp32_consumed[r], compute[r]));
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
        if (c->copy_pipeline_ready && count >= pascal_copy_pipeline_min) {
            pascal_allreduce_fp32_pipeline(c, tensors, compute, start, count);
            continue;
        }
        for (int r = 0; r < 2; ++r) {
            ggml_cuda_set_device(c->dev_ids[r]);
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->fp32_consumed[1 - r], 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(c->fp32_recv[1 - r], c->dev_ids[1 - r],
                static_cast<const float *>(tensors[r]->data) + start, c->dev_ids[r],
                count*sizeof(float), compute[r]));
            CUDA_CHECK(cudaEventRecord(c->fp32_copied[r], compute[r]));
        }
        for (int r = 0; r < 2; ++r) {
            ggml_cuda_set_device(c->dev_ids[r]);
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->fp32_copied[1 - r], 0));
            auto * out = static_cast<float *>(tensors[r]->data) + start;
            pascal_allreduce_fp32_add(out, c->fp32_recv[r], count, r, compute[r]);
            CUDA_CHECK(cudaEventRecord(c->fp32_consumed[r], compute[r]));
        }
    }
    PASCAL_FIRED_MODE("allreduce", "fp32");
    return true;
}

template <bool wide, bool block16>
static void pascal_allreduce_copy_quantized(alexct_p2p_ar * c, ggml_tensor ** tensors, int64_t ne, int mode) {
    if (!c->copy_pipeline_ready || ne < pascal_copy_pipeline_min) {
        lp0091_allreduce<wide, block16>(c, tensors, ne, mode);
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
    using packet = lp0077_packet<wide>;
    using scale = lp0077_scale<wide, block16>;
    for (int k = 0; k < alexct_p2p_ar::copy_chunks; ++k) {
        const int64_t packets = length[k]/16;
        const size_t payload_offset = lp0077_payload_bytes(offset[k], wide);
        const size_t scale_offset = lp0077_scale_bytes(offset[k], wide, block16);
        const int blocks = int(std::min<int64_t>((packets + threads - 1)/threads, 1024));
        for (int r = 0; r < 2; ++r) {
            ggml_cuda_set_device(c->dev_ids[r]);
            auto * payload = reinterpret_cast<packet *>(c->lp0091_sq[r] + payload_offset);
            auto * scales = reinterpret_cast<scale *>(static_cast<char *>(c->lp0091_sd[r]) + scale_offset);
            auto * data = static_cast<const float *>(tensors[r]->data) + offset[k];
            lp0091_quant<wide, block16><<<blocks, threads, 0, compute[r]>>>(data, payload, scales, packets, mode);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(c->copy_input_ready[r][k], compute[r]));

            const cudaStream_t dma = c->copy_stream[r];
            const int peer = 1 - r;
            CUDA_CHECK(cudaStreamWaitEvent(dma, c->copy_input_ready[r][k], 0));
            // The receive allocation is shared with the unchunked path. Both paths
            // publish completion to the same event before a later call can reuse it.
            CUDA_CHECK(cudaStreamWaitEvent(dma, c->lp0091_ev_done[peer], 0));
            CUDA_CHECK(cudaMemcpyPeerAsync(c->lp0091_rq[peer] + payload_offset, c->dev_ids[peer],
                payload, c->dev_ids[r], lp0077_payload_bytes(length[k], wide), dma));
            CUDA_CHECK(cudaMemcpyPeerAsync(static_cast<char *>(c->lp0091_rd[peer]) + scale_offset, c->dev_ids[peer],
                scales, c->dev_ids[r], lp0077_scale_bytes(length[k], wide, block16), dma));
            CUDA_CHECK(cudaEventRecord(c->copy_complete[r][k], dma));
        }
    }

    for (int k = 0; k < alexct_p2p_ar::copy_chunks; ++k) {
        const int64_t packets = length[k]/16;
        const size_t payload_offset = lp0077_payload_bytes(offset[k], wide);
        const size_t scale_offset = lp0077_scale_bytes(offset[k], wide, block16);
        const int blocks = int(std::min<int64_t>((packets + threads - 1)/threads, 1024));
        for (int r = 0; r < 2; ++r) {
            ggml_cuda_set_device(c->dev_ids[r]);
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->copy_complete[r][k], 0));
            CUDA_CHECK(cudaStreamWaitEvent(compute[r], c->copy_complete[1 - r][k], 0));
            lp0091_combine<wide, block16><<<blocks, threads, 0, compute[r]>>>(
                static_cast<float *>(tensors[r]->data) + offset[k],
                reinterpret_cast<const packet *>(c->lp0091_sq[r] + payload_offset),
                reinterpret_cast<const scale *>(static_cast<const char *>(c->lp0091_sd[r]) + scale_offset),
                reinterpret_cast<const packet *>(c->lp0091_rq[r] + payload_offset),
                reinterpret_cast<const scale *>(static_cast<const char *>(c->lp0091_rd[r]) + scale_offset), packets, mode);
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
        if (!c->fp32_recv[r] && !c->fp32_copied[r] && !c->fp32_consumed[r] && !c->copy_stream[r]) {
            continue;
        }
        ggml_cuda_set_device(c->dev_ids[r]);
        if (c->fp32_recv[r])     { (void) cudaFree(c->fp32_recv[r]); }
        if (c->fp32_copied[r])   { (void) cudaEventDestroy(c->fp32_copied[r]); }
        if (c->fp32_consumed[r]) { (void) cudaEventDestroy(c->fp32_consumed[r]); }
        for (int k = 0; k < alexct_p2p_ar::copy_chunks; ++k) {
            if (c->copy_input_ready[r][k])  { (void) cudaEventDestroy(c->copy_input_ready[r][k]); }
            if (c->copy_complete[r][k])   { (void) cudaEventDestroy(c->copy_complete[r][k]); }
        }
        if (c->copy_stream[r]) { (void) cudaStreamDestroy(c->copy_stream[r]); }
    }
}
