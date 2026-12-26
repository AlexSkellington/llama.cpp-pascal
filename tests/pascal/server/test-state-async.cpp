// 0092 state-async (Alex_C_T): background saves of a state that a queue of simulated ubatches keeps overwriting.
// Two compute queues (the lanes of 0090) and one copy queue run on threads of their own, events order them like on the devices.
// Every save has to hold exactly the state after the ubatch it was queued behind. The same run without the wait of the next
// ubatch has to fail, else the test would prove nothing.
#include "../../../src/pascal/server/llama-state-async.h"

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <memory>
#include <vector>

#undef NDEBUG
#include <cassert>

struct event {
    std::mutex m;
    std::condition_variable cv;
    bool set = false;

    void signal() {
        std::lock_guard<std::mutex> l(m);
        set = true;
        cv.notify_all();
    }
    void wait() {
        std::unique_lock<std::mutex> l(m);
        cv.wait(l, [&] { return set; });
    }
};
using event_ptr = std::shared_ptr<event>;

// runs its work in order, like a device stream
struct queue {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::function<void()>> work;
    bool stop = false;
    std::thread th{[this] {
        while (true) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> l(m);
                cv.wait(l, [&] { return stop || !work.empty(); });
                if (work.empty()) {
                    return;
                }
                f = std::move(work.front());
                work.pop_front();
            }
            f();
        }
    }};

    ~queue() {
        {
            std::lock_guard<std::mutex> l(m);
            stop = true;
        }
        cv.notify_all();
        th.join();
    }
    void push(std::function<void()> f) {
        {
            std::lock_guard<std::mutex> l(m);
            work.push_back(std::move(f));
        }
        cv.notify_all();
    }
    event_ptr record() {
        auto e = std::make_shared<event>();
        push([e] { e->signal(); });
        return e;
    }
    void wait(event_ptr e) {
        push([e] { e->wait(); });
    }
};

static void sleep_us(int us) {
    std::this_thread::sleep_for(std::chrono::microseconds(us));
}

static constexpr size_t N = 64*1024;

// returns the number of saves with wrong bytes
static int run(bool order_next, size_t stage_saves, bool read_at_once) {
    std::vector<uint8_t> state(N, 0);
    std::vector<uint8_t> stage(stage_saves*N);
    llama_state_async async;
    queue lane[2];
    queue copy;

    struct save {
        std::vector<uint8_t> data;
        uint8_t want;
    };
    std::vector<std::unique_ptr<save>> saves;
    int bad = 0;
    auto check = [&](save & s) {
        async.finish(s.data.data());
        for (uint8_t b : s.data) {
            if (b != s.want) {
                bad++;
                return;
            }
        }
    };

    event_ptr last_ubatch;
    event_ptr read_done[2]; // the next ubatch of each lane waits for it
    for (int i = 1; i <= 60; ++i) {
        queue & q = lane[i % 2];
        if (last_ubatch) {
            q.wait(last_ubatch);
        }
        if (read_done[i % 2]) {
            q.wait(read_done[i % 2]);
            read_done[i % 2] = nullptr;
        }
        q.push([&state, i] {
            for (size_t k = 0; k < N; k += N/16) {
                memset(state.data() + k, i, N/16);
                sleep_us(5);
            }
        });
        last_ubatch = q.record();

        if (i % 3 == 0) {
            continue; // no save behind this ubatch
        }

        size_t off = async.place(N, stage.size());
        if (off == SIZE_MAX) {
            async.finish_all();
            off = async.place(N, stage.size());
        }
        assert(off + N <= stage.size());

        saves.push_back(std::make_unique<save>());
        save & s = *saves.back();
        s.data.assign(N, 0xa5);
        s.want = (uint8_t) i;

        copy.wait(lane[0].record());
        copy.wait(lane[1].record());
        copy.push([&, off] {
            for (size_t k = 0; k < N; k += N/16) {
                memcpy(stage.data() + off + k, state.data() + k, N/16);
                sleep_us(20);
            }
        });
        event_ptr done = copy.record();
        if (order_next) {
            read_done[0] = read_done[1] = done;
        }
        uint8_t * dst = s.data.data();
        async.add(dst, off + N, [done] { done->wait(); }, [&stage, dst, off] {
            sleep_us(300);
            memcpy(dst, stage.data() + off, N);
        });

        if (read_at_once) {
            check(s);
        }
        if (i % 10 == 0) {
            // an erased save must be complete before its memory goes away
            async.finish(dst);
            check(s);
            saves.pop_back();
        }
        if (i % 25 == 0) {
            // a write from the host (restore): no copy may read the state any more
            async.sync_device();
            assert(done->set);
        }
    }
    for (auto & s : saves) {
        check(*s);
    }
    async.finish_all();
    assert(async.n_used() == 0);
    return bad;
}

int main() {
    for (size_t stage_saves : { 1, 2, 5 }) {
        for (bool read_at_once : { false, true }) {
            const int bad = run(true, stage_saves, read_at_once);
            printf("stage of %zu saves, %s: %d wrong\n", stage_saves, read_at_once ? "read at once" : "read later", bad);
            assert(bad == 0);
        }
    }
    const int bad = run(false, 5, false);
    printf("without the wait of the next ubatch: %d wrong (has to be > 0)\n", bad);
    assert(bad > 0);

    // nothing open: every call returns
    llama_state_async async;
    async.finish(&async);
    async.sync_device();
    async.finish_all();
    assert(async.place(10, 5) == SIZE_MAX && async.place(5, 5) == 0);
    printf("OK\n");
    return 0;
}
