// 0165 / 0066 / 0090: exact all-reduce switch and tensor part accessors.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/meta.md.
// local patch 0165: ask the backend's own comm context to reduce in exact FP32 (false = the backend's default heuristics)
bool ggml_backend_meta_set_exact_allreduce(ggml_backend_t meta_backend, bool exact) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    if (backend_ctx->comm_ctx == nullptr || backend_ctx->backend_configs.empty()) {
        return false;
    }
    using set_exact_t = void (*)(void *, bool);
    set_exact_t f = (set_exact_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
        ggml_backend_get_device(backend_ctx->backend_configs[0].backend)), "ggml_backend_comm_set_exact");
    if (f == nullptr) {
        return false;
    }
    f(backend_ctx->comm_ctx, exact);
    return true;
}

static std::vector<ggml_backend_t> ggml_backend_meta_simple_backends_nowait(ggml_backend_t backend) {
    std::vector<ggml_backend_t> res;
    for (const auto & bc : ((ggml_backend_meta_context *) backend->context)->backend_configs) {
        res.push_back(bc.backend);
    }
    return res;
}

// 0170 (Alex_C_T): the launch thread may launch the next graphs of this backend (long prompts), compute then returns before that
void ggml_backend_meta_launch_defer(ggml_backend_t meta_backend, bool defer) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    ((ggml_backend_meta_context *) meta_backend->context)->lp170_defer = defer && lp170_queue::on();
}

// wait until the graphs of this backend are launched, e.g. before their tensors are built again
void ggml_backend_meta_launch_join(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    lp170_queue::get().join(meta_backend->context);
}

// 0169 (Alex_C_T): true if a write of the whole tensor is staged (0169) and uploaded on the streams of meta_backend, after
// everything it runs now. Then the caller need not wait for the graph that still reads the old values
bool ggml_backend_meta_staged_in_order(ggml_backend_t meta_backend, const struct ggml_tensor * tensor); // also declared in ggml-backend.cpp
bool ggml_backend_meta_staged_in_order(ggml_backend_t meta_backend, const struct ggml_tensor * tensor) {
    if (!PASCAL_ON("0169", true) || !ggml_backend_is_meta(meta_backend) || tensor->view_src != nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return false;
    }
    const size_t n = ggml_backend_meta_n_backends(meta_backend);
    const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (ss.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED || ss.n_segments != 1 || ss.nr[0] != 1 || ggml_backend_meta_buffer_n_bufs(tensor->buffer) != n ||
            !lp169::would_defer(tensor->buffer, tensor, n, ggml_nbytes(tensor))) {
        return false;
    }
    PASCAL_FIRED("0169");
    for (size_t j = 0; j < n; j++) {
        lp169::add_in_flight(ggml_backend_meta_simple_backend(meta_backend, j));
    }
    return true;
}

// local patch 0066
struct ggml_tensor * ggml_backend_meta_tensor_part(const struct ggml_tensor * tensor, size_t index) {
    return ggml_backend_meta_buffer_simple_tensor(tensor, index);
}
struct ggml_backend_meta_split_state ggml_backend_meta_tensor_split_state(const struct ggml_tensor * tensor) {
    return ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
}
// Alex_C.T direct loader: the number of per-device parts of a meta buffer (0 if buf is not a meta buffer)
size_t ggml_backend_meta_buffer_n_parts(ggml_backend_buffer_t buf) {
    return buf && ggml_backend_buffer_is_meta(buf) ? ggml_backend_meta_buffer_n_bufs(buf) : 0;
}

bool ggml_backend_meta_share_lanes(ggml_backend_t meta_backend_a, ggml_backend_t meta_backend_b) {   // local patch 0090
    GGML_ASSERT(ggml_backend_is_meta(meta_backend_a) && ggml_backend_is_meta(meta_backend_b));
    GGML_ASSERT(meta_backend_a->device == meta_backend_b->device);
    auto * ctx_a = (ggml_backend_meta_context *) meta_backend_a->context;
    auto * ctx_b = (ggml_backend_meta_context *) meta_backend_b->context;
    GGML_ASSERT(!ctx_a->lanes && !ctx_b->lanes);
    for (const auto & bc : ctx_a->backend_configs) {   // the lanes are ordered with events on each device
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(bc.backend), &props);
        if (!props.caps.events) {
            return false;
        }
    }
    ctx_a->lanes = std::make_shared<ggml_backend_meta_context::lane_group>();
    ctx_b->lanes = ctx_a->lanes;
    ctx_a->lanes->ctx[0] = ctx_a;
    ctx_a->lanes->ctx[1] = ctx_b;
    return true;
}

