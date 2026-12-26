// 0092 state-async (Alex_C_T): saves of a sequence state that finish in the background.
// Alex_C.T Pascal fork, D5 category "server". The device copies state -> pinned stage are queued behind the last ubatch, a
// thread waits for them and copies stage -> destination. This header holds the host side only: which saves are open, which
// part of the stage each one owns, and who waits for what.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>

struct ggml_backend;

// the device side, from the backend's proc addresses
struct llama_state_async_ops {
    void * (*begin) (struct ggml_backend ** backends, size_t n) = nullptr; // the reads that follow come after all work queued on these backends
    void   (*queued)(void * h) = nullptr; // all reads are queued: the next graph on each of these backends waits for them on the device
    void   (*wait)  (void * h) = nullptr; // the host waits for the reads, any thread
    void   (*free)  (void * h) = nullptr;
};

class llama_state_async {
public:
    ~llama_state_async() {
        finish_all();
    }

    // offset of n free bytes in a stage of size bytes, SIZE_MAX if the open saves leave no room
    size_t place(size_t n, size_t size) {
        std::lock_guard<std::mutex> lock(mtx);
        while (!jobs.empty() && jobs.front().done.load(std::memory_order_acquire)) {
            join_front();
        }
        return used <= size && n <= size - used ? used : SIZE_MAX;
    }

    size_t n_used() {
        std::lock_guard<std::mutex> lock(mtx);
        return used;
    }

    // the save to dst owns the stage up to end. A thread runs wait() (the device copies are done) and copy() (stage -> dst)
    void add(const void * dst, size_t end, std::function<void()> wait, std::function<void()> copy) {
        std::lock_guard<std::mutex> lock(mtx);
        jobs.emplace_back();
        job & j = jobs.back();
        j.dst  = dst;
        j.wait = std::move(wait);
        j.copy = std::move(copy);
        used   = (end + 4095) / 4096 * 4096;
        n_open.store(jobs.size(), std::memory_order_release);
        try {
            j.thread = std::thread([&j] { j.run(); });
        } catch (const std::system_error &) {
            j.run(); // no thread left, finish here
        }
    }

    // the bytes of dst are complete after this call
    void finish(const void * dst) {
        if (n_open.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);
        for (auto it = jobs.begin(); it != jobs.end(); ++it) {
            if (it->dst == dst) {
                join(it);
                return;
            }
        }
    }

    void finish_all() {
        if (n_open.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);
        while (!jobs.empty()) {
            join_front();
        }
    }

    // no device reads a state for an open save after this call. The copies to the destinations may still run
    void sync_device() {
        if (n_open.load(std::memory_order_acquire) == 0) {
            return;
        }
        std::lock_guard<std::mutex> lock(mtx);
        for (auto & j : jobs) {
            j.wait();
        }
    }

private:
    struct job {
        const void * dst = nullptr;
        std::function<void()> wait;
        std::function<void()> copy;
        std::atomic<bool> done{false};
        std::thread thread;

        void run() {
            wait();
            copy();
            done.store(true, std::memory_order_release);
        }
    };

    void join(std::list<job>::iterator it) {
        if (it->thread.joinable()) {
            it->thread.join();
        }
        jobs.erase(it);
        if (jobs.empty()) {
            used = 0; // ranges are only handed out upwards, so the stage is free again when no save is open
        }
        n_open.store(jobs.size(), std::memory_order_release);
    }

    void join_front() {
        join(jobs.begin());
    }

    std::mutex          mtx; // the threads never take it
    std::list<job>      jobs;
    size_t              used = 0;
    std::atomic<size_t> n_open{0};
};

// for writes to a state that no graph does: no open save reads the devices after this call
void llama_state_async_sync_device();

// every open save is complete after this call
void llama_state_async_finish_all();
