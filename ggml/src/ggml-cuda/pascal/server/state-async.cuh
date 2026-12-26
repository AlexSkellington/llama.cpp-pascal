// 0245 state-async (Alex_C_T): reads of device tensors into pinned host memory that nobody waits for.
// Alex_C.T Pascal fork, D5 category "server". Fragment of ggml/src/ggml-cuda/ggml-cuda.cu, not a standalone header.
//
// Between begin() and queued() the buffer reads of this thread go to a stream of their own per device. The stream first waits
// for the work that the given backends have queued. queued() marks these backends: their next graph waits, on the device, for
// the reads. The wait is not put on their streams right away, because the host still synchronizes them before it uploads the
// inputs of that graph, and it would then wait for the reads and all work before them.
struct ggml_cuda_state_read {
    std::vector<ggml_backend_cuda_context *> ctxs;
    std::vector<std::pair<int, cudaEvent_t>> events; // device, all reads on it are done
};

static thread_local ggml_cuda_state_read * lp0245_read = nullptr;

static cudaStream_t lp0245_stream(int device) {
    static std::mutex   mutex;
    static cudaStream_t streams[GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(mutex);
    if (streams[device] == nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamCreateWithFlags(&streams[device], cudaStreamNonBlocking));
    }
    return streams[device];
}

// the stream of a device -> host copy of a buffer
static cudaStream_t ggml_cuda_host_read_stream(int device) {
    return lp0245_read != nullptr ? lp0245_stream(device) : cudaStreamPerThread;
}

static void * ggml_backend_cuda_state_read_begin(ggml_backend_t * backends, size_t n) {
    if (n == 0 || lp0245_read != nullptr) {
        return nullptr;
    }
    for (size_t i = 0; i < n; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }
    auto * read = new ggml_cuda_state_read;
    for (size_t i = 0; i < n; i++) {
        auto * ctx = (ggml_backend_cuda_context *) backends[i]->context;
        ggml_cuda_set_device(ctx->device);
        if (ctx->state_event == nullptr) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ctx->state_event, cudaEventDisableTiming));
        }
        // an earlier read that no graph waited for yet is on the same stream, queued() records the event behind both
        CUDA_CHECK(cudaEventRecord(ctx->state_event, ctx->stream()));
        CUDA_CHECK(cudaStreamWaitEvent(lp0245_stream(ctx->device), ctx->state_event, 0));
        read->ctxs.push_back(ctx);
        if (std::none_of(read->events.begin(), read->events.end(), [&](const auto & e) { return e.first == ctx->device; })) {
            read->events.emplace_back(ctx->device, nullptr);
        }
    }
    lp0245_read = read;
    return read;
}

static void ggml_backend_cuda_state_read_queued(void * h) {
    auto * read = (ggml_cuda_state_read *) h;
    GGML_ASSERT(read != nullptr && read == lp0245_read);
    lp0245_read = nullptr;

    unsigned flags = cudaEventDisableTiming;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    flags |= cudaEventBlockingSync; // the waiting thread sleeps
#endif
    for (auto & [device, event] : read->events) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaEventCreateWithFlags(&event, flags));
        CUDA_CHECK(cudaEventRecord(event, lp0245_stream(device)));
    }
    for (auto * ctx : read->ctxs) {
        ggml_cuda_set_device(ctx->device);
        CUDA_CHECK(cudaEventRecord(ctx->state_event, lp0245_stream(ctx->device)));
        ctx->state_event_wait = true;
    }
    read->ctxs.clear();
}

static void ggml_backend_cuda_state_read_wait(void * h) {
    for (const auto & e : ((ggml_cuda_state_read *) h)->events) {
        CUDA_CHECK(cudaEventSynchronize(e.second));
    }
    lp0199_check();
}

static void ggml_backend_cuda_state_read_free(void * h) {
    auto * read = (ggml_cuda_state_read *) h;
    for (const auto & e : read->events) {
        CUDA_CHECK(cudaEventDestroy(e.second));
    }
    delete read;
}

// graph_compute: a graph may overwrite the state, so it starts after the reads
static void ggml_cuda_state_read_order(ggml_backend_cuda_context * ctx) {
    if (ctx->state_event_wait) {
        ctx->state_event_wait = false;
        // GGML_CUDA_STATE_READ_NOWAIT=1 (test): leave the wait out, to prove that ckpt_check.py sees a state that was overwritten too early
        static const bool nowait = [] { const char * e = getenv("GGML_CUDA_STATE_READ_NOWAIT"); return e != nullptr && atoi(e) != 0; }();
        if (nowait) {
            return;
        }
        CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), ctx->state_event, 0));
    }
}
