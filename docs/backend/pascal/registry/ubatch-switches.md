# ubatch switches

From [ubatch.json](ubatch.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_PASCAL_UBATCH` | env | auto (existing eligibility and switches) | ubatch-policy | Adaptive microbatch fitting and measured caps; off keeps existing reservation bounds. | `ggml/include/ggml-pascal-modes.h:78` | pascal | code |
| `LLAMA_ARG_UBATCH_RESERVE` | CLI env alias | as --ubatch-reserve | ubatch-policy | env form of --ubatch-reserve: adaptive ubatch: size the compute buffer for ubatches of N tokens at the full context, and run larger ones (up to --ubatch-size)... | `common/arg.cpp:1673` | pascal | code (arg help) |
| `LLAMA_KVU_POOL_FULL` | env | off (=1 old pool count) | ubatch-policy | --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools counted once | `src/llama-memory-hybrid-idx.cpp:719` | pascal | ledger |
| `LLAMA_KV_UNIFIED_RES` | env | on (=0 old reserve) | ubatch-policy | --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools counted once | `src/llama-context.cpp:460` | pascal | ledger |
| `LLAMA_RESERVE_LOG` | env | 0 (diag MiB) | ubatch-policy | --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools counted once | `src/llama-context.cpp:4337` | pascal | ledger |
| `LLAMA_UB_ADAPT` | env | on (=0 off) | ubatch-policy | adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger ubatch fits, pick per batch from the memory n_kv bound | `src/pascal/ubatch/llama-ubatch.cpp:148` | pascal | ledger |
| `LLAMA_UB_KV_BUDGET` | env | 0 = off | ubatch-policy | LLAMA_UB_KV_BUDGET / LLAMA_UB_KV_MIN_CTX: halve n_ubatch until n_ubatch * n_kv <= budget (indexer models) | `src/pascal/ubatch/llama-ubatch.cpp:24` | pascal | ledger |
| `LLAMA_UB_KV_MIN_CTX` | env | 0 | ubatch-policy | LLAMA_UB_KV_BUDGET / LLAMA_UB_KV_MIN_CTX: halve n_ubatch until n_ubatch * n_kv <= budget (indexer models) | `src/pascal/ubatch/llama-ubatch.cpp:28` | pascal | ledger |
| `LLAMA_UB_RESERVE` | env | unset (overrides 0) | ubatch-policy | adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger ubatch fits, pick per batch from the memory n_kv bound | `src/llama-context.cpp:411` | pascal | ledger |
| `LLAMA_UB_SPEED_TABLE` | env | unset (no cap) | ubatch-policy | file of the fastest ubatch per model, GPU set and KV length (key <model>\|<gpus>, D1); ub_calibrate.py writes it | `src/pascal/ubatch/llama-ubatch.cpp:56` | #68 | code (read by eye) |
