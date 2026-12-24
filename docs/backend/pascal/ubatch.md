# ubatch: Adaptive ubatch and the per-card ubatch speed table

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/ubatch/` for CUDA code, `src/pascal/ubatch/` for llama code, tests under `tests/pascal/ubatch/`.

## Fork-only files that move here

- `src/llama-ub-profile.h`
- `tests/pascal/ubatch/test_ub_calibrate.py`
- `tests/pascal/ubatch/ub_calibrate.py`
- `tests/test-ub-profile.cpp`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0175 | adaptive-batch-size | adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV length each larger ubatch fits, pick per batch from the memory n_kv bound | `LLAMA_UB_ADAPT`, `LLAMA_UB_RESERVE`, `LLAMA_UB_KV_LOG`, `LLAMA_PASCAL_ON=0175` | yes | opt-in |
| 0175b |  | candidates in steps of res/2; batch bound taken once from the reserve split; table at WARN | - | - | part of 0175 |
| 0175c |  | single-sequence ubatch table (stream-capped measurement) for non-unified caches | - | - | part of 0175 |
| KV-UNIFIED-SIZING | shared-pool-buffer-size | --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) and shared-pool pools counted once | `LLAMA_KVU_POOL_FULL`, `LLAMA_KV_UNIFIED_RES`, `LLAMA_RESERVE_LOG`, `LLAMA_PASCAL_OFF=KV-UNIFIED-SIZING` | yes | default-on |
| UB-KV-BUDGET |  | LLAMA_UB_KV_BUDGET / LLAMA_UB_KV_MIN_CTX: halve n_ubatch until n_ubatch * n_kv <= budget (indexer models) | `LLAMA_UB_KV_BUDGET`, `LLAMA_UB_KV_MIN_CTX`, `LLAMA_UB_KV_LOG` | - | part of 0175 |
| UB-SPEED-TABLE | measured-batch-size-table | LLAMA_UB_SPEED_TABLE: per-GPU-set table caps each prompt batch ubatch by its KV end, measured by ub_calibrate.py | `LLAMA_UB_SPEED_TABLE`, `LLAMA_PASCAL_OFF=UB-SPEED-TABLE` | yes | new |

## Switches

Full rows in [switches.md](switches.md#ubatch).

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
