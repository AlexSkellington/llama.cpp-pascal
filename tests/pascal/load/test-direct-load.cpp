// Alex_C.T direct loader: CPU checks of the read plan, the ring reader and the split of byte ranges over devices
// (src/pascal/load/llama-direct-load-core.h). Writes a temporary file; no GPU.

#include "../../../src/pascal/load/llama-direct-load-core.h"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace llama_dl;

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); ++fails; } } while (0)

// expected bytes of device d for a tensor `src` under layout L
static std::vector<uint8_t> expect_part(const layout & L, const std::vector<uint8_t> & src, int d) {
    if (!L.split) {
        return L.use[d] ? src : std::vector<uint8_t>();
    }
    std::vector<uint8_t> out;
    for (size_t i = 0; i < src.size() / L.block; ++i) {
        for (const piece & pc : L.pieces) {
            if (pc.dev == d) {
                out.insert(out.end(), src.begin() + i*L.block + pc.start, src.begin() + i*L.block + pc.start + pc.size);
            }
        }
    }
    return out;
}

static void test_split(std::mt19937 & rng) {
    for (int iter = 0; iter < 3000; ++iter) {
        layout L;
        L.n_dev = 1 + rng() % 4;
        const size_t n_blocks = 1 + rng() % 9;
        L.split = rng() % 4 != 0;
        size_t total;
        if (L.split) {
            // segments repeated over the devices, as in a fused QKV tensor; one segment without repeats is the plain split
            const int n_seg = 1 + rng() % 3;
            for (int sg = 0; sg < n_seg; ++sg) {
                size_t part[MAX_DEV];
                for (int d = 0; d < L.n_dev; ++d) {
                    part[d] = rng() % 3 == 0 ? 0 : 1 + rng() % 40;
                }
                for (int r = 1 + rng() % 3; r > 0; --r) {
                    for (int d = 0; d < L.n_dev; ++d) {
                        L.add(d, part[d]);
                    }
                }
            }
            if (L.used == 0) {
                L.add(0, 7);
            }
            L.block = L.used;
            total = n_blocks * L.block;
        } else {
            for (int d = 0; d < L.n_dev; ++d) {
                L.use[d] = rng() % 2;
            }
            total = 1 + rng() % 300;
        }
        std::vector<uint8_t> src(total);
        for (auto & b : src) { b = (uint8_t) rng(); }
        std::vector<std::vector<uint8_t>> dev(L.n_dev);
        for (int d = 0; d < L.n_dev; ++d) {
            dev[d].assign(expect_part(L, src, d).size(), 0xEE);
        }
        // feed the tensor in random pieces, as the chunks of a read would
        size_t a = 0;
        while (a < total) {
            const size_t b = std::min(total, a + 1 + rng() % (total / 2 + 3));
            split_range(L, a, b, [&](const copy & c) {
                for (size_t r = 0; r < c.n; ++r) {
                    CHECK(c.dst + r*c.dst_stride + c.size <= dev[c.dev].size(), "copy past device part");
                    CHECK(c.src + r*c.src_stride + c.size <= b - a, "copy past source range");
                    if (c.dst + r*c.dst_stride + c.size <= dev[c.dev].size() && c.src + r*c.src_stride + c.size <= b - a) {
                        memcpy(dev[c.dev].data() + c.dst + r*c.dst_stride, src.data() + a + c.src + r*c.src_stride, c.size);
                    }
                }
            });
            a = b;
        }
        for (int d = 0; d < L.n_dev; ++d) {
            CHECK(dev[d] == expect_part(L, src, d), "iter %d device %d: wrong bytes", iter, d);
        }
    }
}

// writes a file, loads random items through plan_chunks + ring_reader with a lagging consumer, compares the bytes
static void test_reader(std::mt19937 & rng, bool direct) {
#if defined(__linux__)
    char path[] = "/tmp/test-direct-load-XXXXXX";
    const int wfd = mkstemp(path);
    CHECK(wfd >= 0, "mkstemp");
    if (wfd < 0) {
        return;
    }
    const size_t fsize = (3u << 20) + 12345;
    std::vector<uint8_t> data(fsize);
    for (auto & b : data) { b = (uint8_t) rng(); }
    CHECK(write(wfd, data.data(), fsize) == (ssize_t) fsize, "write");
    fsync(wfd);
    close(wfd);
    int fd = open(path, O_RDONLY | (direct ? O_DIRECT : 0));
    if (fd < 0) {
        unlink(path);
        if (direct) {
            printf("O_DIRECT not supported on /tmp, skipped the direct read check\n");
            return;
        }
        CHECK(false, "open");
        return;
    }
    for (int iter = 0; iter < 40; ++iter) {
        std::vector<item> items;
        size_t off = rng() % 5000;
        while (true) {
            const size_t sz = 1 + rng() % 200000;
            if (off + sz > fsize) break;
            items.push_back({0, off, sz});
            off += sz + (rng() % 3 == 0 ? rng() % (2u << 20) : rng() % 64);
        }
        const size_t align = 4096;
        const size_t chunk_size = align * (1 + rng() % 40);
        const std::vector<chunk> chunks = plan_chunks(items, align, 1 << 16, chunk_size, 1 << 20);
        for (const auto & c : chunks) {
            CHECK(c.off % align == 0 && c.len % align == 0 && c.len <= chunk_size, "chunk not aligned");
        }
        const size_t qd = 1 + rng() % 4;
        const size_t n_slots = 2*qd;
        std::vector<uint8_t> ring_mem(n_slots*chunk_size + align);
        uint8_t * ring = (uint8_t *) (((uintptr_t) ring_mem.data() + align - 1) / align * align);
        std::vector<std::vector<uint8_t>> out(items.size());
        std::vector<size_t> got(items.size(), 0);
        for (size_t i = 0; i < items.size(); ++i) { out[i].assign(items[i].size, 0); }
        const std::vector<int> fds = {fd};
        double waited = 0.0;
        {
            ring_reader rr(fds, chunks, ring, chunk_size, n_slots, (int) qd);
            for (size_t c = 0; c < chunks.size(); ++c) {
                const uint8_t * p = rr.wait(c, waited);
                const chunk & ch = chunks[c];
                for (size_t i = ch.item_lo; i < ch.item_hi; ++i) {
                    const size_t lo = std::max(items[i].offs, ch.off);
                    const size_t hi = std::min(items[i].offs + items[i].size, ch.off + ch.len);
                    if (lo < hi) {
                        memcpy(out[i].data() + (lo - items[i].offs), p + (lo - ch.off), hi - lo);
                        got[i] += hi - lo;
                    }
                }
                if (c >= qd) {
                    rr.release(c - qd);
                }
            }
        }
        for (size_t i = 0; i < items.size(); ++i) {
            CHECK(got[i] == items[i].size, "iter %d item %zu: %zu of %zu bytes", iter, i, got[i], items[i].size);
            CHECK(memcmp(out[i].data(), data.data() + items[i].offs, items[i].size) == 0, "iter %d item %zu: wrong bytes", iter, i);
        }
    }
    close(fd);
    unlink(path);
#else
    (void) rng; (void) direct;
#endif
}

int main() {
    std::mt19937 rng(42);
    test_split(rng);
    test_reader(rng, false);
    test_reader(rng, true);
    if (fails) {
        fprintf(stderr, "%d checks failed\n", fails);
        return 1;
    }
    printf("direct load core: all checks passed\n");
    return 0;
}
