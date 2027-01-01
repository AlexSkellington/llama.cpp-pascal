# meta: Tensor-split meta backend: placement, split rules, staging, launch, plan cache

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/meta/` for CUDA code, `src/pascal/meta/` for llama code, tests under `tests/pascal/meta/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/lp169.cu`

## Patches

From [registry/meta.json](registry/meta.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| meta-placement | Meta placement | Device and expert placement, shape-aware tensor splits, and full-width draft inputs. | `GGML_PASCAL_META_PLACEMENT`, `LLAMA_PASCAL_OFF=meta-placement` | yes | default-on |
| meta-scheduling | Meta scheduling | CUDA Graph selection and device workers for parallel launch and prompt overlap. graph-optimize also lets the devices optimize the graph of a tensor split. | `GGML_PASCAL_META_SCHEDULING`, `LLAMA_PASCAL_OFF=meta-scheduling` | yes | default-on |
| meta-memory | Meta memory | Split-state caches, graph planning, allocation guards and shared compute arenas. | `GGML_PASCAL_META_MEMORY`, `LLAMA_PASCAL_OFF=meta-memory` | yes | default-on |
| meta-transfer | Meta transfer | Meta-backend staging, host table reads, peer broadcast and draft reads. | `GGML_PASCAL_META_TRANSFER`, `LLAMA_PASCAL_OFF=meta-transfer` | yes | default-on |

Historical IDs and legacy probe aliases

- `meta-placement` owns `0150`, `0153`, `0153c`, `0179`, `0180`, `P6000-SPLIT`, `QWEN4-SPLIT-SHEXP`, `UP-33778`
- `meta-scheduling` owns `0006`, `0090`, `0157`, `0170`, `0170b`, `0170c`, `0170d`, `0170e`
- `meta-memory` owns `0004`, `0007`, `0057`, `0185b`, `0187e`, `0188`, `0188b`, `upstream-27173`, `0236`
- `meta-transfer` owns `0120`, `0169`, `0169b`, `0169d`, `0169e`, `PLE-TENSOR-GATHER`, `PLE-UVA`, `0234`, `0239`

## Switches

See the [category switch table](registry/meta-switches.md).

- `GGML_META_LP169` (2 (0 off, 1 async copy per input, 2 scatter kernel; any other value acts as 1)): deferred upload of small MIRRORED compute-buffer inputs, staged on the host and uploaded at the next meta grap
- `GGML_META_LP169_MAX` (262144 bytes): deferred upload of small MIRRORED compute-buffer inputs, staged on the host and uploaded at the next meta grap
- `GGML_META_LP170` (2 (0 off, 1 first subgraph only, 2 every subgraph, 3 whole-graph per-device threads; >=4 acts as 2, <0 as 0)): concurrent per-device graph launch: worker threads launch devices 1.. while main thread launches device 0
- `GGML_META_LP170_MAX_NE` (65536): launch threads only for decode-sized graphs (first AllReduce tensor <= GGML_META_LP170_MAX_NE)
- `GGML_META_LP170_SPIN_US` (20000): concurrent per-device graph launch: worker threads launch devices 1.. while main thread launches device 0
- `GGML_META_PLAN_BY_GRAPH` (on (=0 LRU eviction)): plan-by-graph relabels only buffers the graph uses now (fix use of freed buffers)
- `LLAMA_ARG_SPLIT_OVERLAP` (as --split-overlap): env form of --split-overlap / --no-split-overlap: split mode tensor: alternate ubatches of at least 64 tokens 
- `LLAMA_LP0188` (on): shared compute arena: schedulers whose graphs never overlap borrow one set of compute buffers (ggml-alloc/sche
- `LLAMA_LP150` (on): split granularity that splits a segment evenly (Inkling 1152 = 9x128)
- `LLAMA_LP153` (on): VIEW that trims the tail of an axis-0 split keeps exact per-device sizes
- `LLAMA_QWEN4_IDX_UNMIRROR` (off): indexer cache of a layer on one device (devices alternate by layer)
- `LLAMA_QWEN4_PLE_UVA` (off): Qwen4 PLE table in mapped pinned host memory, gathered on the GPU
- `LLAMA_QWEN4_SPLIT_SHEXP` (on (=0 mirrored)): split the Qwen4 shared expert across devices (gate/up rows, down columns) instead of mirroring
- `LLAMA_SPLIT_FORCE` (unset): LLAMA_SPLIT_FORCE regex override + split report at load
- `LLAMA_SPLIT_REPORT` (1): LLAMA_SPLIT_FORCE regex override + split report at load
- `LLAMA_SPLIT_TENSOR_AUTO` (on (=0 off)): -sm tensor: split by free memory when the GPUs differ (P5000 + P6000); =0 keeps the even split

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/meta/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `GGML_PASCAL_META_PLACEMENT` (`off`, `auto`). Pascal split size adjustment for P6000 configurations. Off uses the normal placement policy.
- `GGML_PASCAL_META_SCHEDULING` (`off`, `auto`). Pascal CUDA graph selection and concurrent meta graph launch.
- `GGML_PASCAL_META_MEMORY` (`off`, `auto`). Shared decode compute arenas and reuse of a plan after rebuilding the same graph.
- `GGML_PASCAL_META_TRANSFER` (`off`, `auto`). Deferred input staging and the peer broadcast pass. Off uses ordinary transfers.

Legacy policies govern each eligible route in auto. Core transfer and allocation safeguards apply in both modes.
