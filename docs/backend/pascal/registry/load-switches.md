# load switches

From [load.json](load.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_DIRECT_LOAD` | env | off | load-model | GPU tensors (model and projector) read with O_DIRECT, several reads in flight, into a small pinned ring and uploaded to every GPU while the next chunks are read; no page cache | `src/pascal/load/llama-direct-load.cpp:31` | pascal | code (read by eye) |
| `LLAMA_DIRECT_LOAD_ALIGN` | env | 4096 | load-model | direct loader: O_DIRECT alignment of offsets and sizes, bytes | `src/pascal/load/llama-direct-load.cpp:214` | pascal | code (read by eye) |
| `LLAMA_DIRECT_LOAD_CHUNK_MB` | env | 8 | load-model | direct loader: size of one read and one ring slot, MiB | `src/pascal/load/llama-direct-load.cpp:215` | pascal | code (read by eye) |
| `LLAMA_DIRECT_LOAD_CTX` | env | off | load-model | needs LLAMA_DIRECT_LOAD=1: a thread reads the weights while the contexts are set up; with no stored kv-plan that fits, planning waits for the weights | `src/pascal/load/llama-load-async.cpp:18` | pascal | code (read by eye) |
| `LLAMA_DIRECT_LOAD_QD` | env | 8 | load-model | direct loader: reads in flight (the ring has twice as many slots) | `src/pascal/load/llama-direct-load.cpp:216` | pascal | code (read by eye) |
| `LLAMA_LOAD_HASH` | env | off | load-model | log a hash over every loaded tensor read back from the device (2 = also one line per tensor), to compare load modes | `src/pascal/load/llama-direct-load.cpp:520` | pascal | code (read by eye) |
| `LLAMA_PASCAL_LOAD_MODEL` | env | auto (existing eligibility and switches) | load-model | Optional staged direct disk reads. Off uses the standard loader. | `ggml/include/ggml-pascal-host-modes.h:124` | pascal | code |
