// 0245 state-async (Alex_C_T): llama_context side, see llama-state-async.h.
// Alex_C.T Pascal fork, D5 category "server". Fragment of src/llama-context.cpp, not a standalone header.

// LLAMA_CKPT_CHECK=N (diag): log a hash of every saved sequence state, so that two runs can be compared. A background save also
// fills its destination with a pattern first and holds the bytes back for N ms: a reader that does not wait gets wrong data.
// With this the CPU backend takes the background path too.
static int llama_ckpt_check() {
    static const int ms = [] { const char * e = getenv("LLAMA_CKPT_CHECK"); return e != nullptr ? atoi(e) : 0; }();
    return ms;
}

static std::atomic<int> llama_ckpt_check_n{0};

static void llama_ckpt_check_log(int n, llama_seq_id seq_id, const uint8_t * data, size_t size) {
    uint64_t h = 0xcbf29ce484222325ull;
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        uint64_t w;
        memcpy(&w, data + i, 8);
        h = (h ^ w) * 0x100000001b3ull;
        h ^= h >> 29;
    }
    for (; i < size; ++i) {
        h = (h ^ data[i]) * 0x100000001b3ull;
    }
    LLAMA_LOG_WARN("ckpt-check: save %d seq %d size %zu hash %016" PRIx64 "\n", n, seq_id, size, h);
}

// collects the tensor reads instead of doing them, everything else goes to dst at once
class llama_io_write_async : public llama_io_write_i {
public:
    struct range {
        const ggml_tensor * tensor;
        size_t offset;      // in the tensor
        size_t data_offset; // in dst
        size_t size;
    };

    llama_io_write_async(uint8_t * dst, size_t size) : dst(dst), size(size) {}

    void write(const void * src, size_t n) override {
        check(n);
        memcpy(dst + pos, src, n);
        pos += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t n) override {
        check(n);
        if (n > 0) {
            ranges.push_back({ tensor, offset, pos, n });
        }
        pos += n;
    }

    size_t n_bytes() override {
        return pos;
    }

    std::vector<range> ranges;

private:
    void check(size_t n) const {
        if (n > size - pos) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
    }

    uint8_t * dst;
    size_t size;
    size_t pos = 0;
};

// whether every part of the tensor is on a device of these backends
static bool llama_state_async_reachable(const ggml_tensor * tensor, const std::vector<ggml_backend_t> & devs) {
    auto on_devs = [&](ggml_backend_buffer_t buf) {
        ggml_backend_dev_t dev = buf ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
        return dev != nullptr && !ggml_backend_buffer_is_host(buf) &&
            std::any_of(devs.begin(), devs.end(), [&](ggml_backend_t b) { return ggml_backend_get_device(b) == dev; });
    };
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    const size_t n_parts = ggml_backend_meta_buffer_n_parts(buf);
    if (n_parts == 0) {
        return on_devs(buf);
    }
    for (size_t j = 0; j < n_parts; ++j) {
        const ggml_tensor * part = ggml_backend_meta_tensor_part(tensor, j);
        if (part != nullptr && ggml_nelements(part) > 0 && !on_devs(part->view_src ? part->view_src->buffer : part->buffer)) {
            return false;
        }
    }
    return true;
}

static bool llama_state_async_get_ops(const std::vector<ggml_backend_t> & devs, llama_state_async_ops & ops) {
    ggml_backend_reg_t reg = nullptr;
    for (ggml_backend_t b : devs) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b);
        ggml_backend_reg_t cur = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (cur == nullptr || (reg != nullptr && cur != reg)) {
            return false;
        }
        reg = cur;
    }
    if (reg == nullptr) {
        return false;
    }
    ops.begin  = (decltype(ops.begin))  ggml_backend_reg_get_proc_address(reg, "ggml_backend_state_read_begin");
    ops.queued = (decltype(ops.queued)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_state_read_queued");
    ops.wait   = (decltype(ops.wait))   ggml_backend_reg_get_proc_address(reg, "ggml_backend_state_read_wait");
    ops.free   = (decltype(ops.free))   ggml_backend_reg_get_proc_address(reg, "ggml_backend_state_read_free");
    return ops.begin && ops.queued && ops.wait && ops.free;
}

// queues the reads of the ranges behind all work of devs and hands the rest to a thread. Returns why it cannot, or nullptr
static const char * llama_state_async_queue(std::vector<ggml_backend_t> & devs, const llama_state_async_ops & ops, bool on_host,
        std::vector<llama_io_write_async::range> ranges, uint8_t * dst, size_t n_bytes, llama_seq_id seq_id, int check_n, bool & pending) {
    auto & stage = llama_state_stage_get();

    // 0247: nothing to read (a draft without recurrent state). The order between the contexts needs no wait: prompt reads of the
    // draft hold no all-reduce, and 0200 waits for its other catch-up decodes
    if (ranges.empty() && PASCAL_ON("0247", true) && PASCAL_ON("0200", true)) {
        if (check_n >= 0) {
            llama_ckpt_check_log(check_n, seq_id, dst, n_bytes);
        }
        return nullptr;
    }

    size_t n_stage = 0;
    for (const auto & r : ranges) {
        if (!on_host && !llama_state_async_reachable(r.tensor, devs)) {
            return "a part of the state is not on the devices";
        }
        n_stage = std::max(n_stage, r.data_offset + r.size);
    }

    std::lock_guard<std::mutex> lock(stage.async_mtx);

    size_t    stage_off = 0;
    uint8_t * stage_ptr = nullptr;
    if (n_stage > 0) {
        stage_ptr = stage.get_shared(n_stage, stage_off);
        if (stage_ptr == nullptr) {
            return "the state does not fit into the stage";
        }
    }

    const int64_t t0 = ggml_time_us();

    void * h_raw = ops.begin(devs.data(), devs.size());
    if (h_raw == nullptr) {
        return "the backend refused the reads";
    }
    if (!ranges.empty()) {
        std::vector<const ggml_tensor *> tensors;
        std::vector<size_t> offsets, sizes, data_offsets;
        for (const auto & r : ranges) {
            tensors.push_back(r.tensor);
            offsets.push_back(r.offset);
            sizes.push_back(r.size);
            data_offsets.push_back(r.data_offset);
        }
        ggml_backend_tensor_get_n(tensors.data(), stage_ptr, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
    }
    ops.queued(h_raw);
    std::shared_ptr<void> h(h_raw, ops.free);

    PASCAL_FIRED("0245");

    if (ranges.empty()) {
        // nothing to read, begin() and queued() still keep the order between the contexts
        if (check_n >= 0) {
            llama_ckpt_check_log(check_n, seq_id, dst, n_bytes);
        }
        return nullptr;
    }

    if (llama_ckpt_check() > 0) {
        for (const auto & r : ranges) {
            memset(dst + r.data_offset, 0xa5, r.size);
        }
    }

    const int64_t t1 = ggml_time_us();

    stage.async.add(dst, stage_off + n_stage, [h, wait = ops.wait] { wait(h.get()); },
        [=, ranges = std::move(ranges)] {
            if (llama_ckpt_check() > 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(llama_ckpt_check()));
            }
            const int64_t t2 = ggml_time_us();
            llama_state_par_ranges(ranges.size(), n_stage, [&](size_t i) {
                memcpy(dst + ranges[i].data_offset, stage_ptr + ranges[i].data_offset, ranges[i].size);
            });
            if (llama_ckpt_timing()) {
                LLAMA_LOG_WARN("state_seq_get_data_async: %zu copies %.1f MiB: queued in %.2f ms, on the host after %.2f ms, stage memcpy %.2f ms\n",
                    ranges.size(), n_stage/1048576.0, (t1 - t0)/1000.0, (t2 - t0)/1000.0, (ggml_time_us() - t2)/1000.0);
            }
            if (check_n >= 0) {
                llama_ckpt_check_log(check_n, seq_id, dst, n_bytes);
            }
        });

    pending = true;
    return nullptr;
}

void llama_state_async_sync_device() {
    llama_state_stage_get().async.sync_device();
}

void llama_state_async_finish_all() {
    llama_state_stage_get().async.finish_all();
}

// the device queues that write the memory of this context
void llama_context::state_async_backends(std::vector<ggml_backend_t> & res) const {
    auto add = [&](ggml_backend_t b) {
        if (std::find(res.begin(), res.end(), b) == res.end()) {
            res.push_back(b);
        }
    };
    auto add_all = [&](ggml_backend_t b) {
        if (b == nullptr) {
            return;
        }
        if (ggml_backend_is_meta(b)) {
            for (size_t j = 0; j < ggml_backend_meta_n_backends(b); ++j) {
                add(ggml_backend_meta_simple_backend(b, j));
            }
            return;
        }
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(ggml_backend_get_device(b));
        if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
            add(b);
        }
    };
    for (const auto & b : backends) {
        add_all(b.get());
    }
    add_all(backend_lane1.get()); // 0090: the next ubatch can run on either lane
}

size_t llama_context::state_seq_get_data_async(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, int check_n, bool & pending) {
    pending = false;

    auto & stage = llama_state_stage_get();
    llama_state_stage_init(model);

    // a draft context can use the memory or the rows of its target. The usual path waited for both contexts, so both keep the order
    llama_context * other[2] = { cparams.ctx_other, cparams.ctx_state_src };

    auto fallback = [&](const char * reason) {
        PASCAL_SKIPPED("0245", reason);
        for (llama_context * ctx : other) {
            if (ctx != nullptr) {
                ctx->synchronize();
            }
        }
        synchronize();
        const size_t res = state_seq_get_data(seq_id, dst, size, flags);
        if (check_n >= 0) {
            llama_ckpt_check_log(check_n, seq_id, dst, res);
        }
        return res;
    };

    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        return fallback("the copy stays on the device");
    }
    if (!llama_state_stage::enabled() || stage.buft == nullptr) {
        return fallback("no pinned stage");
    }

    std::vector<ggml_backend_t> devs;
    state_async_backends(devs);
    for (llama_context * ctx : other) {
        if (ctx != nullptr) {
            ctx->state_async_backends(devs);
        }
    }

    llama_state_async_ops ops;
    const bool on_host = devs.empty() && llama_ckpt_check() > 0;
    if (on_host) {
        // the graphs are done when decode returns, so the reads are too when they return
        ops.begin  = [](ggml_backend_t *, size_t) { static char c; return (void *) &c; };
        ops.queued = [](void *) {};
        ops.wait   = [](void *) {};
        ops.free   = [](void *) {};
        synchronize();
    } else if (!llama_state_async_get_ops(devs, ops)) {
        return fallback("the backend has no queued reads");
    }

    llama_io_write_async io(dst, size);
    size_t n_bytes = 0;
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));
        n_bytes = state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception &) {
        return fallback("the state could not be written");
    }

    const char * reason = llama_state_async_queue(devs, ops, on_host, std::move(io.ranges), dst, n_bytes, seq_id, check_n, pending);
    return reason != nullptr ? fallback(reason) : n_bytes;
}

// 0247: the row is written by the queue of this context (llama_nextn_keep_row), so only this queue has to be kept in order
bool llama_context::nextn_get_row_async(int64_t row, float * dst, bool & pending) {
    pending = false;
    const ggml_tensor * t = cparams.ctx_state_src ? cparams.ctx_state_src->h_nextn_dev : nullptr;
    llama_state_stage_init(model);
    std::vector<ggml_backend_t> devs;
    state_async_backends(devs);
    llama_state_async_ops ops;
    if (t == nullptr || row < 0 || row >= t->ne[1] || !PASCAL_ON("0245", true) || !llama_state_stage::enabled() ||
            llama_state_stage_get().buft == nullptr || !llama_state_async_get_ops(devs, ops)) {
        return false;
    }
    return llama_state_async_queue(devs, ops, false, { { t, row*t->nb[1], 0, t->nb[1] } }, (uint8_t *) dst, t->nb[1], -1, -1, pending) == nullptr;
}
