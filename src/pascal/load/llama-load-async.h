#pragma once

// Alex_C.T: the context is set up while the weights are read (0215, opt-in: LLAMA_DIRECT_LOAD_CTX=1 next to
// LLAMA_DIRECT_LOAD=1). docs/backend/pascal/load.md.
//
// The model is allocated on the caller's thread as always. Then one thread reads the weights and the caller gets the
// model back at once, to build contexts with. Nothing may be computed before llama_model::load_wait() returned true.

#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

struct ggml_context;
struct llama_model_loader;

struct llama_load_async {
    // what the reading thread runs: false when the load was cancelled, throws when it failed
    using read_fn = std::function<bool()>;

    llama_load_async();
    ~llama_load_async();   // stops the reading and waits for the thread

    // starts the thread and returns once contexts may be built: the split tables of a tensor-split buffer have no lock, so
    // this waits until the reading thread does not look anything up in them any more. At the latest when all is read.
    void start(read_fn read, bool (*progress)(float, void *), void * progress_data);

    // reading thread: from here on only bytes are read and uploaded
    void ready();

    bool join();     // waits for the thread; false if cancelled, throws what the thread threw
    void cancel() { stop = true; }

    static bool progress(float value, void * self);   // llama_progress_callback for the reading thread

    std::unique_ptr<llama_model_loader> ml;     // the open files and mappings, until all is read
    std::function<void()>               done;   // the rest of the load; runs on the thread that waits

private:
    std::thread             worker;
    std::mutex              mtx;
    std::condition_variable cv;
    bool                    is_ready = false;
    bool                    ok       = false;
    std::exception_ptr      failure;
    std::atomic<bool>       stop{false};
    bool (*                 user_progress)(float, void *) = nullptr;
    void *                  user_data = nullptr;
};

// does the context hold tensors of a tensor-split buffer?
bool llama_load_async_has_split(ggml_context * ctx);

// LLAMA_DIRECT_LOAD_CTX=1, and the direct loader is on
bool llama_load_async_enabled();
