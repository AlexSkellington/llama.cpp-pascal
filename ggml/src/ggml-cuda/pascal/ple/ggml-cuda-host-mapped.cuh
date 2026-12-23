// mapped host buffer type (UVA zero copy) for large gather tables.
// Alex_C.T Pascal fork, D5 category "ple". Fragment of ggml/src/ggml-cuda/ggml-cuda.cu: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/ple.md.
// mapped host buffer type (opt-in, LLAMA_PLE_UVA in llama): pinned host memory that the CUDA kernels read
// in place through UVA (zero copy), so a large gather table such as the Qwen4 PLE table stays in system RAM while
// the GPU gathers its rows over PCIe. Nothing allocates this type unless the caller asks for it by name.

static const char * ggml_backend_cuda_host_mapped_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host_Mapped";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host_mapped(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_mapped_buffer_type_name;
}

// true when every device reads the mapped host address ptr at that same address (UVA)
static bool ggml_cuda_host_mapped_same_ptr(void * ptr) {
    int prev_device = 0;
    CUDA_CHECK(cudaGetDevice(&prev_device));
    bool same_ptr = true;
    for (int id = 0; id < ggml_cuda_info().device_count && same_ptr; ++id) {
        int uva = 0;
        void * dptr = nullptr;
        CUDA_CHECK(cudaSetDevice(id));
        if (cudaDeviceGetAttribute(&uva, cudaDevAttrUnifiedAddressing, id) != cudaSuccess || !uva ||
            cudaHostGetDevicePointer(&dptr, ptr, 0) != cudaSuccess || dptr != ptr) {
            (void)cudaGetLastError();
            same_ptr = false;
        }
    }
    CUDA_CHECK(cudaSetDevice(prev_device));
    return same_ptr;
}

static size_t ggml_cuda_host_page_size() {
#ifdef _WIN32
    return 4096;
#else
    const long p = sysconf(_SC_PAGESIZE);
    return p > 0 ? (size_t) p : 4096;
#endif
}

static ggml_backend_buffer_t ggml_backend_cuda_host_mapped_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = nullptr;
    // portable: pinned for every device; mapped: every device may read it
    cudaError_t err = cudaHostAlloc(&ptr, std::max<size_t>(size, 1), cudaHostAllocPortable | cudaHostAllocMapped);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: failed to allocate %.2f MiB of mapped pinned memory (%s), using a CPU buffer instead\n",
                __func__, size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    // the kernels take the host pointer as is, which needs UVA: the device pointer must equal the host pointer
    if (!ggml_cuda_host_mapped_same_ptr(ptr)) {
        CUDA_CHECK(cudaFreeHost(ptr));
        GGML_LOG_WARN("%s: a device cannot read mapped host memory at its host address (no UVA), using a CPU buffer instead\n",
                __func__);
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_host_mapped_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host_mapped = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_mapped_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_mapped_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ NULL, // one tensor (the whole table) must fit in one buffer
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host_mapped;
}

static void ggml_backend_cuda_host_mapped_registered_free(ggml_backend_buffer_t buffer) {
    const uintptr_t page = ggml_cuda_host_page_size();
    void * base = (void *) ((uintptr_t) buffer->context & ~(page - 1));
    if (cudaHostUnregister(base) != cudaSuccess) {
        (void)cudaGetLastError();
    }
}

// CUDA_Host_Mapped buffer over existing read-only host memory (e.g. the file mapping of a model), registered in place:
// the same bytes as a pinned copy, without the copy. Returns nullptr when registration or the UVA check fails.
static ggml_backend_buffer_t ggml_backend_cuda_host_mapped_buffer_from_ptr(void * ptr, size_t size) {
    if (ptr == nullptr || size == 0 || (uintptr_t) ptr % TENSOR_ALIGNMENT != 0 || ggml_cuda_info().device_count == 0) {
        return nullptr;
    }
    const uintptr_t page = ggml_cuda_host_page_size();
    const uintptr_t beg  = (uintptr_t) ptr & ~(page - 1);
    const uintptr_t end  = ((uintptr_t) ptr + size + page - 1) & ~(page - 1);
    cudaError_t err = cudaHostRegister((void *) beg, end - beg,
            cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cannot register %.2f MiB of host memory as mapped (%s)\n", __func__,
                (end - beg) / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }
    if (!ggml_cuda_host_mapped_same_ptr(ptr)) {
        CUDA_CHECK(cudaHostUnregister((void *) beg));
        GGML_LOG_WARN("%s: a device cannot read the registered memory at its host address (no UVA)\n", __func__);
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = ggml_backend_cuda_host_mapped_buffer_type();
    buffer->iface.free_buffer = ggml_backend_cuda_host_mapped_registered_free;
    return buffer;
}
