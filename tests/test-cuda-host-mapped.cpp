// test-cuda-host-mapped: LLAMA_PLE_UVA (legacy LLAMA_QWEN4_PLE_UVA) check.
//
// A gather table in the CUDA_Host_Mapped buffer (pinned host memory the GPU reads in place through UVA) must give
// the same rows, bit for bit, as the same table copied to VRAM, on every CUDA device, for each table type the PLE
// table can have. The same holds for a read-only file mapping registered in place (the mmap load path, no pinned copy).
// Prints one line per device and type, then PASS or FAIL; exit code 0 only on PASS.
// Without a CUDA backend it prints SKIP and exits 0.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

using buft_fn_t = ggml_backend_buffer_type_t (*)(void);

// gather n_idx rows of a [ne0, n_rows] table of type `type` on `backend`, with the table in `table_buft`
static std::vector<float> gather(ggml_backend_t backend, ggml_backend_buffer_type_t table_buft, ggml_type type,
                                 int64_t ne0, int64_t n_rows, const std::vector<uint8_t> & table_data,
                                 const std::vector<int32_t> & idx, std::string & table_buf_name) {
    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };

    ggml_context * ctx_t = ggml_init(ip);
    ggml_tensor * table = ggml_new_tensor_2d(ctx_t, type, ne0, n_rows);
    ggml_backend_buffer_t buf_t = ggml_backend_alloc_ctx_tensors_from_buft(ctx_t, table_buft);
    table_buf_name = ggml_backend_buffer_name(buf_t);
    ggml_backend_tensor_set(table, table_data.data(), 0, table_data.size());

    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) idx.size());
    ggml_tensor * out  = ggml_get_rows(ctx, table, rows);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    const ggml_status st = ggml_backend_graph_compute(backend, gf);

    std::vector<float> res;
    if (st == GGML_STATUS_SUCCESS) {
        res.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_buffer_free(buf_t);
    ggml_free(ctx_t);
    return res;
}

using from_ptr_fn_t = ggml_backend_buffer_t (*)(void *, size_t);

// the table as a tensor of a GGUF file: written at an offset that is 32-aligned but not page-aligned, mapped read-only,
// registered in place and gathered; empty result when the in-place registration is refused
static std::vector<float> gather_in_place(ggml_backend_t backend, from_ptr_fn_t from_ptr, ggml_type type,
                                          int64_t ne0, int64_t n_rows, const std::vector<uint8_t> & table_data,
                                          const std::vector<int32_t> & idx, std::string & table_buf_name) {
    std::vector<float> res;
#ifndef _WIN32
    const size_t lead = 4096 + 96;
    char path[] = "/tmp/test-cuda-host-mapped-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        return res;
    }
    unlink(path);
    std::vector<uint8_t> pad(lead, 0x5a);
    bool written = write(fd, pad.data(), pad.size()) == (ssize_t) pad.size() &&
                   write(fd, table_data.data(), table_data.size()) == (ssize_t) table_data.size();
    const size_t map_size = lead + table_data.size();
    void * map = written ? mmap(nullptr, map_size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    if (map == MAP_FAILED) {
        return res;
    }

    ggml_init_params ip = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx_t = ggml_init(ip);
    ggml_tensor * table = ggml_new_tensor_2d(ctx_t, type, ne0, n_rows);
    ggml_backend_buffer_t buf_t = from_ptr((char *) map + lead, table_data.size());
    if (buf_t != nullptr) {
        table_buf_name = ggml_backend_buffer_name(buf_t);
        ggml_backend_tensor_alloc(buf_t, table, (char *) map + lead);

        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) idx.size());
        ggml_tensor * out  = ggml_get_rows(ctx, table, rows);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(rows, idx.data(), 0, idx.size() * sizeof(int32_t));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        if (ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS) {
            res.resize(ggml_nelements(out));
            ggml_backend_tensor_get(out, res.data(), 0, ggml_nbytes(out));
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_buffer_free(buf_t);   // unregisters before the unmap
    }
    ggml_free(ctx_t);
    munmap(map, map_size);
#else
    (void) backend; (void) from_ptr; (void) type; (void) ne0; (void) n_rows; (void) table_data; (void) idx;
    table_buf_name = "skipped on Windows";
#endif
    return res;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    if (!reg) {
        printf("SKIP: no CUDA backend\n");
        return 0;
    }
    auto * fn = (buft_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_mapped_buffer_type");
    if (!fn) {
        printf("FAIL: this build has no ggml_backend_cuda_host_mapped_buffer_type\n");
        return 1;
    }
    ggml_backend_buffer_type_t mapped = fn();
    auto * from_ptr = (from_ptr_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_mapped_buffer_from_ptr");
    if (!from_ptr) {
        printf("FAIL: this build has no ggml_backend_cuda_host_mapped_buffer_from_ptr\n");
        return 1;
    }

    // the PLE table row length is the PLE head dim; 256 covers every block size, and a mid-size table keeps this quick
    const int64_t ne0    = 256;
    const int64_t n_rows = 65537;
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_Q4_K };

    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    std::vector<float> src(ne0 * n_rows);
    for (auto & v : src) {
        v = dist(rng);
    }

    // decode-like (16 rows) and prefill-like (16 x 512 rows) gathers, with the first and last row included
    std::vector<std::vector<int32_t>> idx_sets(2);
    for (size_t s = 0; s < idx_sets.size(); ++s) {
        std::uniform_int_distribution<int32_t> pick(0, (int32_t) n_rows - 1);
        const size_t n = s == 0 ? 16 : 16 * 512;
        idx_sets[s].push_back(0);
        idx_sets[s].push_back((int32_t) n_rows - 1);
        while (idx_sets[s].size() < n) {
            idx_sets[s].push_back(pick(rng));
        }
    }

    bool ok = true;
    const size_t n_dev = ggml_backend_reg_dev_count(reg);
    for (size_t d = 0; d < n_dev; ++d) {
        ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, d);
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (!backend) {
            printf("FAIL: cannot init %s\n", ggml_backend_dev_name(dev));
            ok = false;
            continue;
        }
        if (!ggml_backend_dev_supports_buft(dev, mapped)) {
            printf("FAIL: %s does not accept the mapped buffer type\n", ggml_backend_dev_name(dev));
            ok = false;
        }
        for (ggml_type type : types) {
            std::vector<uint8_t> data(ggml_row_size(type, ne0) * n_rows);
            if (type == GGML_TYPE_F32) {
                memcpy(data.data(), src.data(), data.size());
            } else {
                ggml_quantize_chunk(type, src.data(), data.data(), 0, n_rows, ne0, nullptr);
            }
            for (size_t s = 0; s < idx_sets.size(); ++s) {
                std::string name_m, name_v;
                const auto res_m = gather(backend, mapped, type, ne0, n_rows, data, idx_sets[s], name_m);
                const auto res_v = gather(backend, ggml_backend_get_default_buffer_type(backend), type, ne0, n_rows, data, idx_sets[s], name_v);
                const bool mapped_used = name_m.find("Host_Mapped") != std::string::npos;
                const bool same = !res_m.empty() && res_m.size() == res_v.size() &&
                    memcmp(res_m.data(), res_v.data(), res_m.size() * sizeof(float)) == 0;
                // Two identical CUDA results do not establish parity with the CPU
                // gather used for Qwen4's Q8_0 table before tensor-split UVA.
                bool cpu_ok = true;
                if (same && type == GGML_TYPE_Q8_0) {
                    const size_t stride = ggml_row_size(type, ne0);
                    std::vector<float> row(ne0);
                    for (size_t i = 0; i < idx_sets[s].size(); ++i) {
                        const auto * ptr = data.data() + stride*idx_sets[s][i];
                        ggml_get_type_traits(type)->to_float(ptr, row.data(), ne0);
                        if (memcmp(row.data(), res_m.data() + i*ne0, ne0*sizeof(float)) != 0) {
                            printf("FAIL: CPU reference differs at index %zu\n", i);
                            cpu_ok = false;
                            break;
                        }
                    }
                }
                const bool pass = mapped_used && same && cpu_ok;
                ok &= pass;
                printf("%s %-5s %5zu rows: table in %s, %s -> %s\n", ggml_backend_dev_name(dev), ggml_type_name(type),
                       idx_sets[s].size(), name_m.c_str(), same ? "bit-identical to the VRAM copy" : "DIFFERS from the VRAM copy",
                       pass ? "PASS" : "FAIL");

#ifndef _WIN32
                // the mmap load path: the file range registered in place must gather the same rows
                std::string name_f;
                const auto res_f = gather_in_place(backend, from_ptr, type, ne0, n_rows, data, idx_sets[s], name_f);
                const bool same_f = !res_f.empty() && res_f.size() == res_v.size() &&
                    memcmp(res_f.data(), res_v.data(), res_f.size() * sizeof(float)) == 0;
                const bool pass_f = same_f && name_f.find("Host_Mapped") != std::string::npos;
                ok &= pass_f;
                printf("%s %-5s %5zu rows: file mapping registered in place (%s), %s -> %s\n", ggml_backend_dev_name(dev),
                       ggml_type_name(type), idx_sets[s].size(), name_f.empty() ? "registration refused" : name_f.c_str(),
                       same_f ? "bit-identical to the VRAM copy" : "DIFFERS or not run", pass_f ? "PASS" : "FAIL");
#endif
            }
        }
        ggml_backend_free(backend);
    }

    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
