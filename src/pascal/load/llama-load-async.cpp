// Alex_C.T: the context is set up while the weights are read (0215, opt-in: LLAMA_DIRECT_LOAD_CTX=1).
// docs/backend/pascal/load.md.

#include "llama-load-async.h"
#include "llama-direct-load.h"

#include "../../llama-ext.h"
#include "../../llama-impl.h"
#include "../../llama-model.h"
#include "../../llama-model-loader.h"

#include "../../../ggml/src/ggml-backend-impl.h"

#include <cstdlib>

bool llama_load_async_enabled() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_DIRECT_LOAD_CTX");
        return v && atoi(v) != 0;
    }();
    return on && llama_direct_load_enabled();
}

bool llama_load_async_has_split(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->buffer && ggml_backend_buffer_is_meta(t->buffer)) {
            return true;
        }
    }
    return false;
}

llama_load_async::llama_load_async() = default;

llama_load_async::~llama_load_async() {
    cancel();
    if (worker.joinable()) {
        worker.join();
    }
}

void llama_load_async::start(read_fn read, bool (*progress)(float, void *), void * progress_data) {
    user_progress = progress;
    user_data     = progress_data;
    worker = std::thread([this, read = std::move(read)] {
        try {
            ok = read();
        } catch (...) {
            failure = std::current_exception();
        }
        ready();
    });
    std::unique_lock<std::mutex> lock(mtx);
    cv.wait(lock, [this] { return is_ready; });
}

void llama_load_async::ready() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        is_ready = true;
    }
    cv.notify_all();
}

bool llama_load_async::join() {
    if (worker.joinable()) {
        worker.join();
    }
    if (failure) {
        std::rethrow_exception(failure);
    }
    return ok;
}

bool llama_load_async::progress(float value, void * self) {
    auto * job = static_cast<llama_load_async *>(self);
    if (job->stop) {
        return false;
    }
    return !job->user_progress || job->user_progress(value, job->user_data);
}

bool llama_model::load_wait() {
    if (!load_async) {
        return !load_failed;
    }
    const std::unique_ptr<llama_load_async> job = std::move(load_async);
    load_failed = true;
    const int64_t t0 = ggml_time_us();
    try {
        if (!job->join()) {
            LLAMA_LOG_INFO("%s: cancelled model load\n", __func__);
            return false;
        }
        const int64_t t1 = ggml_time_us();
        job->done();
        t_load_us = ggml_time_us() - t_start_us;
        LLAMA_LOG_INFO("%s: direct load: the weights are in, %.2f s after the context set-up\n", __func__, (t1 - t0) / 1e6);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading model: %s\n", __func__, err.what());
        LLAMA_LOG_ERROR("%s: failed to load model\n", __func__);
        return false;
    }
    load_failed = false;
    return true;
}

void llama_model::load_cancel() {
    if (load_async) {
        load_async.reset();
        load_failed = true;
    }
}

bool llama_model_load_pending(const llama_model * model) {
    return model->load_async != nullptr;
}

bool llama_model_load_wait(llama_model * model) {
    return model->load_wait();
}

void llama_model_load_cancel(llama_model * model) {
    model->load_cancel();
}
