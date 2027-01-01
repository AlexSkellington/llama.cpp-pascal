#pragma once

// Alex_C.T direct loader (Alex_C.T Pascal fork), the parts without ggml: the read plan, the ring reader and the
// split of a tensor byte range over devices. Header only, so tests/pascal/load/test-direct-load.cpp can run it on a CPU.
//
// The loader reads the model files with O_DIRECT (no page cache) in large chunks, several in flight, into a small ring of
// pinned buffers. The consumer uploads each chunk to every GPU that holds part of it while the next chunks are read, and
// a slot is read again only after its uploads finished.

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <unistd.h>
#endif

namespace llama_dl {

constexpr int MAX_DEV = 16;

// one tensor to load: its bytes are [offs, offs + size) of file `file`
struct item {
    int    file;
    size_t offs;
    size_t size;
};

// one read: [off, off + len) of `file`, both multiples of the alignment; items [item_lo, item_hi) overlap it
struct chunk {
    int    file;
    size_t off;
    size_t len;
    size_t item_lo;
    size_t item_hi;
};

// items must be sorted by (file, offs). Items closer than max_gap bytes are read in one run; each run starts at a multiple
// of run_align and is cut into chunks of at most chunk_size bytes (both multiples of align).
inline std::vector<chunk> plan_chunks(const std::vector<item> & items, size_t align, size_t run_align, size_t chunk_size,
        size_t max_gap) {
    std::vector<chunk> out;
    size_t i = 0;
    while (i < items.size()) {
        const int file = items[i].file;
        size_t j   = i + 1;
        size_t end = items[i].offs + items[i].size;
        while (j < items.size() && items[j].file == file && items[j].offs <= end + max_gap) {
            end = std::max(end, items[j].offs + items[j].size);
            ++j;
        }
        const size_t run_begin = items[i].offs / run_align * run_align;
        const size_t run_end   = (end + align - 1) / align * align;
        size_t lo = i;
        for (size_t off = run_begin; off < run_end; off += chunk_size) {
            const size_t len = std::min(chunk_size, run_end - off);
            while (lo < j && items[lo].offs + items[lo].size <= off) {
                ++lo;
            }
            size_t hi = lo;
            while (hi < j && items[hi].offs < off + len) {
                ++hi;
            }
            out.push_back({file, off, len, lo, hi});
        }
        i = j;
    }
    return out;
}

// how one tensor's bytes go to the devices.
//   whole: every device with use[d] gets the full tensor (a plain device buffer, a mirrored or a one-device tensor)
//   split: the tensor is a sequence of blocks of `block` bytes, and every block is cut into the same pieces; device d stores
//          its pieces of a block back to back, part[d] bytes per block (one piece per device, or more for fused tensors)
struct piece {
    int    dev;
    size_t start;   // in the block
    size_t size;
    size_t dst;     // in the device's part of the block
};

struct layout {
    bool   split = false;
    int    n_dev = 0;
    bool   use  [MAX_DEV] = {};
    size_t block = 0;
    size_t part [MAX_DEV] = {};
    size_t used = 0;             // bytes of the block given out so far
    std::vector<piece> pieces;

    void add(int dev, size_t size) {
        if (size > 0) {
            pieces.push_back({dev, used, size, part[dev]});
            part[dev] += size;
            used      += size;
            use[dev]   = true;
        }
    }
};

// one copy: n rows of `size` bytes from src + i*src_stride (src relative to the start of the range) to dst + i*dst_stride
// (dst relative to the start of the device's part of the tensor)
struct copy {
    int    dev;
    size_t dst;
    size_t src;
    size_t size;
    size_t n;
    size_t dst_stride;
    size_t src_stride;
};

// the copies for tensor bytes [a, b)
template <typename F>
inline void split_range(const layout & L, size_t a, size_t b, F && emit) {
    if (a >= b) {
        return;
    }
    if (!L.split) {
        for (int d = 0; d < L.n_dev; ++d) {
            if (L.use[d]) {
                emit(copy{d, a, 0, b - a, 1, 0, 0});
            }
        }
        return;
    }
    const size_t B  = L.block;
    const size_t i0 = a / B;
    const size_t i1 = (b - 1) / B;
    for (const piece & pc : L.pieces) {
        const size_t p = L.part[pc.dev];
        auto partial = [&](size_t i) {
            const size_t lo = std::max(a, i*B + pc.start);
            const size_t hi = std::min(b, i*B + pc.start + pc.size);
            if (lo < hi) {
                emit(copy{pc.dev, i*p + pc.dst + (lo - i*B - pc.start), lo - a, hi - lo, 1, 0, 0});
            }
        };
        partial(i0);
        if (i1 > i0 + 1) {
            const size_t n = i1 - i0 - 1;
            emit(copy{pc.dev, (i0 + 1)*p + pc.dst, (i0 + 1)*B + pc.start - a, pc.size, n, p, B});
        }
        if (i1 != i0) {
            partial(i1);
        }
    }
}

// reads chunks into a ring of n_slots slots of slot_size bytes with n_threads threads. Chunk c goes to slot c % n_slots and
// is read only after chunk c - n_slots was released; the consumer waits for chunks and releases them in order.
class ring_reader {
public:
    ring_reader(const std::vector<int> & fds, const std::vector<chunk> & chunks, uint8_t * ring, size_t slot_size,
            size_t n_slots, int n_threads)
        : fds(fds), chunks(chunks), ring(ring), slot_size(slot_size), n_slots(n_slots), ready(n_slots, SIZE_MAX), got(n_slots, 0) {
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back([this] { work(); });
        }
    }

    ~ring_reader() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            stopping = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    // pointer to chunk c once it is read; adds the time spent waiting to `waited` (seconds)
    uint8_t * wait(size_t c, double & waited) {
        const auto t0 = std::chrono::steady_clock::now();
        std::unique_lock<std::mutex> lock(mtx);
        cv.wait(lock, [&] { return ready[c % n_slots] == c || !error.empty(); });
        waited += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!error.empty()) {
            throw std::runtime_error(error);
        }
        return ring + (c % n_slots) * slot_size;
    }

    // bytes of chunk c the file had; less than its length only at the end of the file. After wait(c)
    size_t filled(size_t c) const { return got[c % n_slots]; }

    // the slot of chunk c (the oldest unreleased one) may be read again
    void release(size_t c) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            if (c + 1 > released) {
                released = c + 1;
            }
        }
        cv.notify_all();
    }

private:
    void work() {
        for (;;) {
            const size_t c = next.fetch_add(1);
            if (c >= chunks.size()) {
                return;
            }
            {
                std::unique_lock<std::mutex> lock(mtx);
                cv.wait(lock, [&] { return stopping || c < released + n_slots; });
                if (stopping) {
                    return;
                }
            }
            const chunk & ch = chunks[c];
            uint8_t * dst = ring + (c % n_slots) * slot_size;
            std::string err;
            size_t done = 0;
#if defined(__linux__)
            while (done < ch.len) {
                const ssize_t r = pread(fds[ch.file], dst + done, ch.len - done, (off_t) (ch.off + done));
                if (r < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    err = std::string("direct load: read failed: ") + strerror(errno);
                    break;
                }
                if (r == 0) {
                    break;   // end of file: the rest of the slot is past the last tensor, unless the file got shorter (filled)
                }
                done += (size_t) r;
            }
#else
            (void) fds;
            (void) ch;
            (void) dst;
            err = "direct load: not supported on this platform";
#endif
            {
                std::lock_guard<std::mutex> lock(mtx);
                if (!err.empty()) {
                    error = err;
                } else {
                    ready[c % n_slots] = c;
                    got[c % n_slots]   = done;
                }
            }
            cv.notify_all();
        }
    }

    const std::vector<int>   & fds;
    const std::vector<chunk> & chunks;
    uint8_t * ring;
    size_t    slot_size;
    size_t    n_slots;

    std::mutex              mtx;
    std::condition_variable cv;
    std::vector<size_t>     ready;      // per slot: the chunk it holds, once read
    std::vector<size_t>     got;        // per slot: the bytes read for it
    size_t                  released = 0;
    bool                    stopping = false;
    std::string             error;
    std::atomic<size_t>     next{0};
    std::vector<std::thread> threads;
};

} // namespace llama_dl
