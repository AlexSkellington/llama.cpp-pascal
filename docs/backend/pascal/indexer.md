# indexer: QSA lightning indexer, hybrid index memory and sparse attention

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/indexer/` for CUDA code, `src/pascal/indexer/` for llama code, tests under `tests/pascal/indexer/`.

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0171 | k-pool mark generations kept in the memory (one vector per idx cache), not rebuilt per batch | default-on | KEEP |
| 0171b | diagnostic LLAMA_LP171=0: old per-context marks for an A/B in one binary | diagnostic-only | REMOVE AFTER PROOF |
| 0172 | sparse (QSA, n_kv_max>0) masks: per-(query tile, 32-cell) live flags and the DP4A kernels skip dead KV tiles (bit-exact) | default-on | KEEP |
| 0172-live-tiles | named work: 0172 sparse-mask live tiles in the DP4A kernels | default-on | MERGE INTO 0172 |
| 0172b | declare the live-tile pool buffer before dst_tmp (VMM pool frees LIFO) | default-on | MERGE INTO 0172 |
| 0173 | QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics | default-on | KEEP |
| 0174 | small-batch lightning indexer over IQ4_NL k-pool rows, one key per thread, bit-exact | default-on | KEEP |
| 0174b | one token per block + smaller blocks for short contexts | reverted | ARCHIVE |
| 0174c | back to one block per key range with token loop, 8-byte row loads, from 1024 pools up | default-on | MERGE INTO 0174 |
| 0176 | QSA scores/selects/attends per token chunk inside a large ubatch | opt-in | NEEDS HARDWARE |
| 0176b | chunks only for single-stream ubatches | opt-in | MERGE INTO 0176 |
| 0176c | chunks only at short KV (LLAMA_QSA_CHUNK_KV) | opt-in | MERGE INTO 0176 |
| 0176d | QSA chunks opt-in (default 0) | opt-in | MERGE INTO 0176 |
| 0186 | sparse masks keep the 0172 live tiles for prompt ubatches >= 1024 rows (they used to lose to the dense KV_max scan) | default-on | REWORK |
| IDX-POOLED-COMPACT | LLAMA_IDX_POOLED_COMPACT: pooled indexer keys in a per-layer store with one row per pool | opt-in | NEEDS HARDWARE |
| QSA-PREFIX-BYPASS | upstream PR #33873: skip the QSA indexer while every live pool fits in top-k | opt-in | NEEDS HARDWARE |

## Switches

Full rows in [switches.md](switches.md#indexer).

- `GGML_CUDA_LP0186` (on): sparse masks keep the 0172 live tiles for prompt ubatches >= 1024 rows (they used to lose to the dense KV_max 
- `GGML_CUDA_LP172` (on): sparse (QSA, n_kv_max>0) masks: per-(query tile, 32-cell) live flags and the DP4A kernels skip dead KV tiles (
- `GGML_CUDA_LP174` (on (only exact leading '0' disables)): small-batch lightning indexer over IQ4_NL k-pool rows, one key per thread, bit-exact
- `LLAMA_IDX_POOLED_COMPACT` (off): LLAMA_IDX_POOLED_COMPACT: pooled indexer keys in a per-layer store with one row per pool
- `LLAMA_LP171` (on): k-pool mark generations kept in the memory (one vector per idx cache), not rebuilt per batch
- `LLAMA_LP173` (on (first char '0' = off)): QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics
- `LLAMA_LP173_MTP` (on (diag)): QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics
- `LLAMA_QSA_CHUNK` (0 = off (0176d)): QSA scores/selects/attends per token chunk inside a large ubatch
- `LLAMA_QSA_CHUNK_KV` (32768): QSA scores/selects/attends per token chunk inside a large ubatch
- `LLAMA_QSA_PREFIX_BYPASS` (off): upstream PR #33873: skip the QSA indexer while every live pool fits in top-k

## Status

- Layout: not moved yet (D5 waits for #67 to #70 to merge).
