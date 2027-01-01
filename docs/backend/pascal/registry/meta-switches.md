# meta switches

From [meta.json](meta.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_PLE_TENSOR_GATHER` | env | on | meta-transfer | with LLAMA_PLE_UVA under -sm tensor each GPU gathers the table rows itself; 0 = the CPU gathers them | `ggml/src/ggml-backend.cpp:1543`<br>`src/llama-model.cpp:2313` | pascal | code |
| `GGML_META_LP169` | env | 2 (0 off, 1 async copy per input, 2 scatter kernel; any other value acts as 1) | meta-transfer | deferred upload of small MIRRORED compute-buffer inputs, staged on the host and uploaded at the next meta graph_compute | `ggml/src/pascal/meta/meta-input-staging.h:81` | pascal | ledger |
| `GGML_META_LP169_MAX` | env | 262144 bytes | meta-transfer | deferred upload of small MIRRORED compute-buffer inputs, staged on the host and uploaded at the next meta graph_compute | `ggml/src/pascal/meta/meta-input-staging.h:96` | pascal | ledger |
| `GGML_META_LP170` | env | 2 (0 off, 1 first subgraph only, 2 every subgraph, 3 whole-graph per-device threads; >=4 acts as 2, <0 as 0) | meta-scheduling | concurrent per-device graph launch: worker threads launch devices 1.. while main thread launches device 0 | `ggml/src/pascal/meta/meta-launch.h:20` | pascal | ledger |
| `GGML_META_LP170_MAX_NE` | env | 65536 | meta-scheduling | launch threads only for decode-sized graphs (first AllReduce tensor <= GGML_META_LP170_MAX_NE) | `ggml/src/pascal/meta/meta-launch.h:28` | pascal | ledger |
| `GGML_META_LP170_QUEUE` | env | 1 | meta-scheduling | one launch thread takes prompt graphs without outputs, the caller prepares the next graph meanwhile; 0 = the caller launches them | `ggml/src/pascal/meta/meta-launch-queue.h:10` | pascal | ledger |
| `GGML_META_LP170_SPIN_US` | env | 3000 | meta-scheduling | concurrent per-device graph launch: worker threads launch devices 1.. while main thread launches device 0 | `ggml/src/pascal/meta/meta-launch.h:32` | pascal | ledger |
| `GGML_META_PLAN_BY_GRAPH` | env | on (=0 LRU eviction) | meta-memory | plan-by-graph relabels only buffers the graph uses now (fix use of freed buffers) | `ggml/src/ggml-backend-meta.cpp:3005` | pascal | ledger |
| `GGML_PASCAL_META_MEMORY` | env | auto (existing eligibility and switches) | meta-memory | Shared decode compute arenas and reuse of a plan after rebuilding the same graph. | `ggml/include/ggml-pascal-host-modes.h:47` | pascal | code |
| `GGML_PASCAL_META_PLACEMENT` | env | auto (existing eligibility and switches) | meta-placement | Pascal split size adjustment for P6000 configurations. Off uses the normal placement policy. | `ggml/include/ggml-pascal-host-modes.h:31` | pascal | code |
| `GGML_PASCAL_META_SCHEDULING` | env | auto (existing eligibility and switches) | meta-scheduling | Pascal CUDA graph selection and concurrent meta graph launch. | `ggml/include/ggml-pascal-host-modes.h:39` | pascal | code |
| `GGML_PASCAL_META_TRANSFER` | env | auto (existing eligibility and switches) | meta-transfer | Deferred input staging and the peer broadcast pass. Off uses ordinary transfers. | `ggml/include/ggml-pascal-host-modes.h:55` | pascal | code |
| `LLAMA_ARG_SPLIT_OVERLAP` | CLI env alias | as --split-overlap | meta-scheduling | env form of --split-overlap / --no-split-overlap: split mode tensor: alternate ubatches of at least 64 tokens between two schedulers, so that the AllReduce of... | `common/arg.cpp:1724` | pascal | code (arg help) |
| `LLAMA_LP0188` | env | on | meta-memory | shared compute arena: schedulers whose graphs never overlap borrow one set of compute buffers (ggml-alloc/sched part) | `src/pascal/fit/llama-fit.cpp:186` | pascal | ledger |
| `LLAMA_LP150` | env | on | meta-placement | split granularity that splits a segment evenly (Inkling 1152 = 9x128) | `src/llama-model.cpp:1280` | pascal | ledger |
| `LLAMA_LP153` | env | on | meta-placement | VIEW that trims the tail of an axis-0 split keeps exact per-device sizes | `src/llama-model.cpp:929` | pascal | ledger |
| `LLAMA_META_BCAST_PASS` | env | off (=1 on) | meta-transfer | meta backend pre-allocation broadcast pass (flags one-device tensors meeting split sources with GGML_TENSOR_FLAG_BCAST) (0234) | `ggml/src/pascal/meta/meta-bcast-pass.h:19`<br>`tests/pascal/meta/test-meta-bcast-pass.cpp:91` | pascal | code |
| `LLAMA_PLE_UVA` | env | off | meta-transfer | per-layer token embedding (PLE) table in mapped pinned host memory, gathered on the GPU | `src/llama-model.cpp:2302` | split ladder | code (read by eye) |
| `LLAMA_PLE_UVA_COPY` | env | off | meta-transfer | =1 with LLAMA_PLE_UVA: a pinned copy of the PLE table instead of registering its file mapping in place | `src/llama-model.cpp:2320` | pascal | code |
| `LLAMA_QWEN4_PLE_UVA` | env | off | meta-transfer | old name of LLAMA_PLE_UVA (still works, warns) | `src/llama-model.cpp:2302` | pascal | ledger |
| `LLAMA_QWEN4_SPLIT_SHEXP` | env | on (=0 mirrored) | meta-placement | old name of LLAMA_SPLIT_SHEXP (still works, warns) | `src/llama-model.cpp:551` | pascal | ledger |
| `LLAMA_SPLIT_FORCE` | env | unset | meta-placement | LLAMA_SPLIT_FORCE regex override + split report at load | `src/llama-model.cpp:469` | pascal | ledger |
| `LLAMA_SPLIT_LADDER` | env | layer | indexer-storage, meta-placement | placement ladder under -sm tensor: layer (default) = a per-layer cache the rules mirror goes one device per layer when the context's probe finds the graph can keep it there; mirror keeps such caches mirrored | `src/pascal/meta/llama-split-ladder.h:5` | split ladder | code (read by eye) |
| `LLAMA_SPLIT_REPORT` | env | 1 | meta-placement | split report at load, logged at WARN with the ladder rung per group (split, layer, mirrored, pinned dN, host); 2 = every group and every cache tensor | `src/llama-model.cpp:1335`<br>`src/llama-model.cpp:1425` | pascal | ledger |
| `LLAMA_SPLIT_SHEXP` | env | on (=0 mirrored) | meta-placement | split a shared expert across devices (gate/up rows, down columns) instead of mirroring | `src/llama-model.cpp:551` | split ladder | code (read by eye) |
| `LLAMA_SPLIT_TENSOR_AUTO` | env | on (=0 off) | meta-placement | -sm tensor: split by free memory when the GPUs differ (P5000 + P6000); =0 keeps the even split | `src/llama-model.cpp:511` | #67 | code (read by eye) |
