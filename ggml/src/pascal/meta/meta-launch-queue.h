// 0170 (Alex_C_T): one thread that launches the graphs of long prompts in order.
// Alex_C.T Pascal fork, D5 category "meta". Fragment of ggml/src/ggml-backend-meta.cpp.
// A device queue holds about 1000 kernels, a prompt graph has more, so the launching thread stands still until the devices have done
// most of it. With this queue the caller prepares the next graph in that time. A job has an owner, the meta backend whose streams it
// uses. Whoever uses these streams otherwise waits for the jobs of the owner first (ggml_backend_meta_simple_backend), events are
// recorded by the queue. GGML_META_LP170_QUEUE=0: the caller launches everything.
class lp170_queue {
public:
    static bool on() {
        static const bool v = [] { const char * e = getenv("GGML_META_LP170_QUEUE"); return PASCAL_ON("0170", true) && (e == nullptr || atoi(e) != 0); }();
        return ggml_pascal_meta_scheduling_on() && v;
    }
    static lp170_queue & get() {
        static lp170_queue * q = new lp170_queue; // never freed: the thread sleeps in it until the process ends
        return *q;
    }

    void push(const void * owner, std::function<ggml_status()> fn) {
        std::lock_guard<std::mutex> lock(m);
        if (!started) {
            started = true;
            std::thread([this] { run(); }).detach();
        }
        jobs.push_back({ owner, std::move(fn) });
        n_open.fetch_add(1);
        cv_job.notify_one();
    }

    bool idle() const {
        return n_open.load(std::memory_order_acquire) == 0;
    }

    bool has(const void * owner) {
        if (idle()) {
            return false;
        }
        std::lock_guard<std::mutex> lock(m);
        return has_locked(owner);
    }

    // until no job of the owner is left, nullptr: no job at all
    void join(const void * owner) {
        if (idle()) {
            return;
        }
        std::unique_lock<std::mutex> lock(m);
        cv_done.wait(lock, [&] { return owner == nullptr ? jobs.empty() : !has_locked(owner); });
    }

    // the first error since the last call
    ggml_status take_error() {
        return (ggml_status) error.exchange(GGML_STATUS_SUCCESS);
    }

private:
    struct job {
        const void *                 owner;
        std::function<ggml_status()> fn;
    };

    bool has_locked(const void * owner) const {
        return std::any_of(jobs.begin(), jobs.end(), [&](const job & j) { return j.owner == owner; });
    }

    [[noreturn]] void run() { // the thread is detached and waits for work until the process ends
        std::unique_lock<std::mutex> lock(m);
        for (;;) {
            cv_job.wait(lock, [&] { return !jobs.empty(); });
            job & j = jobs.front(); // stays in the list while it runs
            lock.unlock();
            const ggml_status st = j.fn();
            if (st != GGML_STATUS_SUCCESS) {
                error.store(st);
            }
            lock.lock();
            jobs.pop_front();
            n_open.fetch_sub(1, std::memory_order_release);
            cv_done.notify_all();
        }
    }

    std::mutex              m;
    std::condition_variable cv_job;
    std::condition_variable cv_done;
    std::list<job>          jobs;
    std::atomic<int>        n_open{0};
    std::atomic<int>        error{GGML_STATUS_SUCCESS};
    bool                    started = false;
};
