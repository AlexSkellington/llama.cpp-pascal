#pragma once

// Alex_C.T direct loader (Alex_C.T Pascal fork), opt-in: LLAMA_DIRECT_LOAD=1. docs/backend/pascal/load.md.

#include "llama.h"

#include <cstddef>
#include <functional>
#include <unordered_set>
#include <vector>

struct llama_direct_load_item {
    ggml_tensor * tensor;   // in a GPU buffer (a device buffer or a tensor-split meta buffer)
    int           file;     // index into the fds passed to llama_direct_load
    size_t        offs;     // byte offset of the tensor data in that file
};

// LLAMA_DIRECT_LOAD=1
LLAMA_API bool llama_direct_load_enabled();

// reads the items with O_DIRECT into a small pinned ring, several reads in flight, and uploads each chunk to every GPU
// that holds part of it while the next ones are read. fds are the open model files (reopened here with O_DIRECT).
// Tensors it loaded go to `loaded` and their bytes to `loaded_bytes`; the others (layouts it does not handle, or all of
// them when O_DIRECT is refused) are left for the caller's usual path. progress(bytes done) returns false to cancel,
// which makes this return false. started(split_left) is called once every layout is known and only reads and uploads are
// left; split_left: some tensors of a tensor-split buffer are left to the usual path.
bool llama_direct_load(const std::vector<llama_direct_load_item> & items, const std::vector<int> & fds,
        std::unordered_set<const ggml_tensor *> & loaded, size_t & loaded_bytes, const std::function<bool(size_t)> & progress,
        const std::function<void(bool)> & started = {});

// the same for the tensors of one file given by name (the projector); the file index of the items is 0.
// Throws if a tensor ends past the end of the file.
LLAMA_API bool llama_direct_load_file(const char * fname, const std::vector<llama_direct_load_item> & items,
        std::unordered_set<const ggml_tensor *> & loaded, size_t & loaded_bytes, const std::function<bool(size_t)> & progress);

// with the direct loader and mmap: note a host tensor that stays mapped (the whole-file prefetch is skipped) ...
void llama_direct_load_warm_add(int fd, size_t offs, size_t size);
// ... and read all noted tensors into the page cache on a background thread; call it when the GPU tensors are loaded
void llama_direct_load_warm_start();

// LLAMA_LOAD_HASH=1: one log line with a hash over every loaded tensor (name and bytes, read back from the device);
// LLAMA_LOAD_HASH=2 also logs one line per tensor. Compare it between load modes: the bytes must be the same.
LLAMA_API void llama_direct_load_hash_log(const std::vector<ggml_context *> & ctxs);
