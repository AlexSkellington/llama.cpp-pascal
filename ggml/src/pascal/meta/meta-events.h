// 0239 meta-events (Alex_C_T): an event of the meta backend is one event per device.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp.
// caps.events stays false, so the scheduler keeps its behavior. Only callers that ask for an event get one: the MTP draft
// can then read the target's h_nextn rows from the device buffer instead of through host memory.
static std::vector<ggml_backend_t> ggml_backend_meta_simple_backends_nowait(ggml_backend_t backend);

struct ggml_backend_meta_event_context {
    std::vector<ggml_backend_event_t> events; // [device]
    std::atomic<int> n_pending{0};            // 0170: records that the launch thread still has to do
};

// 0170: the event has to be recorded before anyone waits for it
static void ggml_backend_meta_event_settle(ggml_backend_event_t event) {
    if (((ggml_backend_meta_event_context *) event->context)->n_pending.load(std::memory_order_acquire) > 0) {
        lp170_queue::get().join(nullptr);
    }
}

static void ggml_backend_meta_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    auto * ctx = (ggml_backend_meta_event_context *) event->context;
    ggml_backend_meta_event_settle(event);
    for (ggml_backend_event_t ev : ctx->events) {
        ggml_backend_event_free(ev);
    }
    delete ctx;
    delete event;

    GGML_UNUSED(dev);
}

static ggml_backend_event_t ggml_backend_meta_device_event_new(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    if (!PASCAL_ON("0239", true)) {
        return nullptr;
    }
    const auto * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    auto * event = new ggml_backend_event{ dev, new ggml_backend_meta_event_context };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_event_t ev = ggml_backend_event_new(simple_dev);
        if (ev == nullptr) {
            ggml_backend_meta_device_event_free(dev, event);
            return nullptr;
        }
        ((ggml_backend_meta_event_context *) event->context)->events.push_back(ev);
    }
    return event;
}

static void ggml_backend_meta_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    ggml_backend_meta_event_settle(event);
    for (ggml_backend_event_t ev : ((ggml_backend_meta_event_context *) event->context)->events) {
        ggml_backend_event_synchronize(ev);
    }

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    PASCAL_FIRED("0239");
    auto * ctx = (ggml_backend_meta_event_context *) event->context;
    const auto & events = ctx->events;
    if (lp170_queue::get().has(backend->context)) { // 0170: behind the graph that is not launched yet
        std::vector<ggml_backend_t> simple = ggml_backend_meta_simple_backends_nowait(backend);
        ctx->n_pending.fetch_add(1);
        lp170_queue::get().push(backend->context, [ctx, simple] {
            for (size_t j = 0; j < ctx->events.size(); j++) {
                ggml_backend_event_record(ctx->events[j], simple[j]);
            }
            ctx->n_pending.fetch_sub(1, std::memory_order_release);
            return GGML_STATUS_SUCCESS;
        });
        return;
    }
    for (size_t j = 0; j < events.size(); j++) {
        ggml_backend_event_record(events[j], ggml_backend_meta_simple_backend(backend, j));
    }
}

static void ggml_backend_meta_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_meta_event_settle(event);
    const auto & events = ((ggml_backend_meta_event_context *) event->context)->events;
    for (size_t j = 0; j < events.size(); j++) {
        ggml_backend_event_wait(ggml_backend_meta_simple_backend(backend, j), events[j]);
    }
}
