# ubatch: Adaptive ubatch and the per-card ubatch speed table

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/ubatch/` for CUDA code, `src/pascal/ubatch/` for llama code, tests under `tests/pascal/ubatch/`.

## Fork-only files that move here

- `src/llama-ub-profile.h`
- `tests/pascal/ubatch/test_ub_calibrate.py`
- `tests/pascal/ubatch/ub_calibrate.py`
- `tests/test-ub-profile.cpp`

## Patches

From [registry/ubatch.json](registry/ubatch.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| ubatch-policy | Ubatch policy | Automatic microbatch sizing, shared-pool budget and measured throughput tables. | `GGML_CUDA_PASCAL_UBATCH`, `LLAMA_PASCAL_OFF=ubatch-policy` | yes | default-on |

Historical IDs and legacy probe aliases

- `ubatch-policy` owns `0175`, `0175b`, `0175c`, `KV-UNIFIED-SIZING`, `UB-KV-BUDGET`, `UB-SPEED-TABLE`

## Switches

See the [category switch table](registry/ubatch-switches.md).

- `LLAMA_ARG_UBATCH_RESERVE` (as --ubatch-reserve): env form of --ubatch-reserve: adaptive ubatch: size the compute buffer for ubatches of N tokens at the full co
- `LLAMA_KVU_POOL_FULL` (off (=1 old pool count)): --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools 
- `LLAMA_KV_UNIFIED_RES` (on (=0 old reserve)): --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools 
- `LLAMA_RESERVE_LOG` (0 (diag MiB)): --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools 
- `LLAMA_UB_ADAPT` (on (=0 off)): adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger u
- `LLAMA_UB_KV_BUDGET` (0 = off): LLAMA_UB_KV_BUDGET / LLAMA_UB_KV_MIN_CTX: halve n_ubatch until n_ubatch * n_kv <= budget (indexer models)
- `LLAMA_UB_KV_MIN_CTX` (0): LLAMA_UB_KV_BUDGET / LLAMA_UB_KV_MIN_CTX: halve n_ubatch until n_ubatch * n_kv <= budget (indexer models)
- `LLAMA_UB_RESERVE` (unset (overrides 0)): adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger u
- `LLAMA_UB_SPEED_TABLE` (unset (no cap)): file of the fastest ubatch per model, GPU set and KV length (key <model>|<gpus>, D1); ub_calibrate.py writes i

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/ubatch/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `GGML_CUDA_PASCAL_UBATCH` (`off`, `auto`). Adaptive microbatch fitting and measured caps; off keeps existing reservation bounds.

Off leaves the reserved microbatch and existing capacity limits in effect. It bypasses the adaptive fit table and measured speed table.
