// 0170b: one rank's half of the direct-P2P all-reduce.
// Alex_C.T Pascal fork, D5 category "allreduce". Fragment of ggml/src/ggml-cuda/ggml-cuda.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/allreduce.md.
// local patch 0170b: one rank's half of the direct-P2P all-reduce (lp0029), so that each device's launch thread can
// enqueue its own half (the two kernels meet through device flags; no host ordering between the ranks is needed).
// dry = true only tells whether this tensor pair takes exactly the lp0029 path of ggml_backend_cuda_comm_allreduce_nccl.
static bool ggml_backend_cuda_comm_lp170_rank(void * comm_ctx_v, struct ggml_tensor ** tensors, int rank, bool dry) {
#ifdef GGML_USE_NCCL
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * c = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (c->try_allreduce != ggml_backend_cuda_comm_try_allreduce_nccl || c->backends.size() != 2 || !c->p2p.lp0029_ready) {
        return false;
    }
    const int64_t ne = ggml_nelements(tensors[0]);
    if (ne == 0) {
        return true; // nothing to reduce (same as the full call)
    }
    if (tensors[0]->flags & GGML_TENSOR_FLAG_BCAST) {
        return false;
    }
    if (ggml_nelements(tensors[1]) != ne || !(c->p2p.lp165_exact || ne < 32768) || ne > c->p2p.lp0029_max ||
            tensors[0]->type != GGML_TYPE_F32 || tensors[1]->type != GGML_TYPE_F32 ||
            !ggml_is_contiguously_allocated(tensors[0]) || !ggml_is_contiguously_allocated(tensors[1])) {
        return false;
    }
    if (dry) {
        return true;
    }
    ggml_backend_cuda_context * Alex_C_T_ctx = (ggml_backend_cuda_context *) c->backends[rank]->context;
    Alex_C_T_optime_ar(Alex_C_T_ctx, true);    // Alex_C.T 0218: this rank's all-reduce time
    const bool ok = lp0029_rank(&c->p2p, tensors, rank, ne);   // local patch 0170b: pascal/allreduce
    Alex_C_T_optime_ar(Alex_C_T_ctx, false);
    Alex_C_T_ctx->queued++; // 0169d
    return ok;
#else
    GGML_UNUSED(comm_ctx_v); GGML_UNUSED(tensors); GGML_UNUSED(rank); GGML_UNUSED(dry);
    return false;
#endif // GGML_USE_NCCL
}

// GGML_TENSOR_FLAG_BCAST: one device computed the tensor, the other gets an exact copy (any type, any size).
static bool ggml_backend_cuda_comm_bcast(ggml_backend_cuda_comm_context * c, struct ggml_tensor ** tensors) {
    if (c->backends.size() != 2 || (tensors[0]->flags & GGML_TENSOR_FLAG_BCAST) == 0) {
        return false;
    }
    const bool comp0 = tensors[0]->flags & GGML_TENSOR_FLAG_COMPUTE;
    const bool comp1 = tensors[1]->flags & GGML_TENSOR_FLAG_COMPUTE;
    if (comp0 == comp1) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);
    if (nbytes == 0) {
        return true;
    }
    GGML_ASSERT(ggml_nbytes(tensors[1]) == nbytes);
    const int src = comp0 ? 0 : 1;
    const int dst = 1 - src;
    ggml_backend_cuda_context * ctx_src = (ggml_backend_cuda_context *) c->backends[src]->context;
    ggml_backend_cuda_context * ctx_dst = (ggml_backend_cuda_context *) c->backends[dst]->context;
    static cudaEvent_t ev[2]      = {nullptr, nullptr};
    static cudaEvent_t ev_free[2] = {nullptr, nullptr};
    // the destination memory can still be in use by an earlier node on the destination stream
    ggml_cuda_set_device(ctx_dst->device);
    if (ev_free[dst] == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev_free[dst], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(ev_free[dst], ctx_dst->stream()));
    ggml_cuda_set_device(ctx_src->device);
    if (ev[src] == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[src], cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaStreamWaitEvent(ctx_src->stream(), ev_free[dst], 0));
    CUDA_CHECK(cudaMemcpyPeerAsync(tensors[dst]->data, ctx_dst->device, tensors[src]->data, ctx_src->device, nbytes, ctx_src->stream()));
    CUDA_CHECK(cudaEventRecord(ev[src], ctx_src->stream()));
    ggml_cuda_set_device(ctx_dst->device);
    CUDA_CHECK(cudaStreamWaitEvent(ctx_dst->stream(), ev[src], 0));
    return true;
}

