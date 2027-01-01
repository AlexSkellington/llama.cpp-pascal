# indexer switches

From [indexer.json](indexer.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_INDEXER_DP2A` | env | off | indexer-score | Stage INT16 queries for the SM 6.1 short-batch indexer. | `ggml/src/ggml-cuda/lightning-indexer.cu:748` | pascal | code |
| `GGML_CUDA_LP0186` | env | on | indexer-storage | sparse masks keep the 0172 live tiles for prompt ubatches >= 1024 rows (they used to lose to the dense KV_max scan) | `ggml/src/ggml-cuda/fattn-common.cuh:996` | pascal | ledger |
| `GGML_CUDA_LP172` | env | on | indexer-storage | sparse (QSA, n_kv_max>0) masks: per-(query tile, 32-cell) live flags and the DP4A kernels skip dead KV tiles (bit-exact) | `ggml/src/ggml-cuda/fattn-common.cuh:780` | pascal | ledger |
| `GGML_CUDA_LP174` | env | on (only exact leading '0' disables) | indexer-score | small-batch lightning indexer over IQ4_NL k-pool rows, one key per thread, bit-exact | `ggml/src/ggml-cuda/pascal/indexer/indexer-iq4nl.cuh:40` | pascal | ledger |
| `GGML_CUDA_PASCAL_INDEXER_SCORE` | env | unset (legacy; normally fp32) | indexer-score | Select the Pascal indexer score path. fp32-stream keeps FP32 scoring and uses streaming loads for eligible linear IQ4_NL sweeps larger than L2. dp2a selects INT16 queries for eligible IQ4_NL and Q8_0 keys. | `ggml/src/ggml-cuda/lightning-indexer.cu:738` | pascal | code |
| `GGML_CUDA_PASCAL_INDEXER_STORAGE` | env | auto (existing eligibility and switches) | indexer-storage | Compact pooled keys, shared generation marks and indexer-cache placement. compact requests compact storage when eligible. | `ggml/include/ggml-pascal-modes.h:102` | pascal | code |
| `LLAMA_IDX_KV_TYPE` | env | off | indexer-cache | Set to q8_0 for Qwen4 with IQ4_NL main keys and indexer layers on SM 6.1. | `src/llama-memory-hybrid-idx.cpp:101` | pascal | code |
| `LLAMA_IDX_POOLED_COMPACT` | env | off | indexer-storage | LLAMA_IDX_POOLED_COMPACT: pooled indexer keys in a per-layer store with one row per pool | `src/llama-memory-hybrid-idx.cpp:162` | pascal | ledger |
| `LLAMA_LP171` | env | on | indexer-storage | k-pool mark generations kept in the memory (one vector per idx cache), not rebuilt per batch | `src/llama-memory-hybrid-idx.cpp:996` | pascal | ledger |
| `LLAMA_LP173` | env | on (first char '0' = off) | indexer-score | QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics | `src/llama-context.cpp:2596`<br>`src/models/qwen4exp.cpp:1241` | pascal | ledger |
| `LLAMA_LP173_MTP` | env | on (diag) | indexer-score | QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics | `src/llama-context.cpp:2596`<br>`src/models/qwen4exp.cpp:1243` | pascal | ledger |
| `LLAMA_PASCAL_INDEXER_CACHE` | env | unset (legacy; inherits main K) | indexer-cache | off inherits main K; iq4_nl and q8_0 select the Qwen4 indexer K type on the eligible SM 6.1 route. | `src/llama-memory-hybrid-idx.cpp:91` | pascal | code |
| `LLAMA_QSA_CHUNK` | env | 0 = off (0176d) | indexer-storage | QSA scores/selects/attends per token chunk inside a large ubatch | `src/models/qwen4exp.cpp:1722` | pascal | ledger |
| `LLAMA_QSA_CHUNK_KV` | env | 32768 | indexer-storage | QSA scores/selects/attends per token chunk inside a large ubatch | `src/models/qwen4exp.cpp:1726` | pascal | ledger |
| `LLAMA_QSA_PREFIX_BYPASS` | env | on (=0 off) | indexer-score | upstream PR #33873: skip the QSA indexer while every live pool fits in top-k | `src/models/qwen4exp.cpp:859` | pascal | ledger |
| `LLAMA_QWEN4_IDX_UNMIRROR` | env | off | indexer-storage | old name: =1 is LLAMA_SPLIT_LADDER=layer, =0 is =mirror (still works, warns) | `src/pascal/meta/llama-split-ladder.h:17` | pascal | ledger |
