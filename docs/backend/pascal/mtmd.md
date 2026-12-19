# mtmd: Multimodal projector split and reservation

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/mtmd/` for CUDA code, `src/pascal/mtmd/` for llama code, tests under `tests/pascal/mtmd/`.

## Fork-only files that move here

- `tools/mtmd/mtmd-pool-reserve.h`

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0163 | tensor-split projector with -sm tensor | default-on | KEEP |
| 0165 | mtmd side: split projector all-reduces in exact FP32 | default-on | MERGE INTO 0163 |

## Switches

Full rows in [switches.md](switches.md#mtmd).

- `LLAMA_MMPROJ_SPLIT` (1 (0 off, 2 any type)): tensor-split projector with -sm tensor
- `MTMD_LP165` (on): mtmd side: split projector all-reduces in exact FP32

## Status

- Layout: not moved yet (D5 waits for #67 to #70 to merge).
