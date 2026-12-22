# meta: Tensor-split meta backend: placement, split rules, staging, launch, plan cache

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/meta/` for CUDA code, `src/pascal/meta/` for llama code, tests under `tests/pascal/meta/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/lp169.cu`

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0004 | no-cache attention: pad the mask only for head size >= 512; skip ggml_pad of K/V when n_kv_pad == 0 | default-on | KEEP |
| 0006 | CUDA graphs enabled on Pascal (cut-off Volta -> Pascal) | default-on | KEEP |
| 0007 | split-state cache: a tensor whose bytes changed refreshes only its own entry when its split state is unchanged | default-on | KEEP |
| 0057 | split-state cache as unordered_map, single lookup, GGML_BACKEND_META_MAX_DEVICES 16->4 | build-time | KEEP |
| 0090 | split-overlap lanes: two meta backends alternate ubatches >=64 tokens so one AllReduce overlaps the other's compute (meta part: lane events/state-touch waits) | opt-in | KEEP |
| 0120 | single-row get/set of per-head split tensors: one strided copy per GPU and segment | default-on | KEEP |
| 0150 | split granularity that splits a segment evenly (Inkling 1152 = 9x128) | default-on | KEEP |
| 0153 | VIEW that trims the tail of an axis-0 split keeps exact per-device sizes | default-on | KEEP |
| 0153 | model side: Inkling output head split again instead of mirrored | default-on | KEEP |
| 0153c | per-device strides for exact padding-trim views | default-on | MERGE INTO 0153 |
| 0157 | split overlap (0090) allowed with input-layer tensor overrides (PLE table on CPU) | default-on | KEEP |
| 0169 | deferred upload of small MIRRORED compute-buffer inputs, staged on the host and uploaded at the next meta graph_compute | default-on | KEEP |
| 0169b | one scatter kernel per GPU uploads all staged inputs (mode 2) | default-on | MERGE INTO 0169 |
| 0169c | one H2D DMA of packed inputs + per-GPU segment table into a VRAM staging buffer, scatter reads VRAM | default-on | MERGE INTO 0169 |
| 0169d | no flush in meta synchronize | default-on | MERGE INTO 0169 |
| 0169e | stage only inputs <= GGML_META_LP169_MAX; direct writes flush staged ones only on range overlap | default-on | MERGE INTO 0169 |
| 0169f | ring of 8 pinned/VRAM staging slots; a flush waits only for the slot it reuses | default-on | MERGE INTO 0169 |
| 0170 | concurrent per-device graph launch: worker threads launch devices 1.. while main thread launches device 0 | default-on | KEEP |
| 0170b | GGML_META_LP170=3: each device thread enqueues its whole sequence including its half of every lp0029 AllReduce | opt-in | REMOVE AFTER PROOF |
| 0170c | mode 3 spin barrier after each AllReduce half (fixes the 0170b lazy-module-load deadlock) | opt-in | MERGE INTO 0170b |
| 0170d | GGML_META_LP170 default 2 | default-on | MERGE INTO 0170 |
| 0170e | launch threads only for decode-sized graphs (first AllReduce tensor <= GGML_META_LP170_MAX_NE) | default-on | MERGE INTO 0170 |
| 0179 | split the Qwen4 shared expert across devices (gate/up rows, down columns) instead of mirroring | default-on | KEEP |
| 0180 | LLAMA_SPLIT_FORCE regex override + split report at load | default-on | KEEP |
| 0185b | plan-by-graph relabels only buffers the graph uses now (fix use of freed buffers) | default-on | MERGE INTO 0185 |
| 0187e | meta buffer type: min free memory of its devices; failed simple allocation returns NULL instead of aborting | default-on | KEEP |
| 0188 | shared compute arena: schedulers whose graphs never overlap borrow one set of compute buffers (ggml-alloc/sched part) | default-on | KEEP |
| 0188b | resolve split-state sources iteratively (no unbounded recursion after a cache clear) | default-on | KEEP |
| P6000-SPLIT | -sm tensor splits by total memory when the GPUs differ by more than 1/16 (P5000 + P6000); -ts or LLAMA_SPLIT_TENSOR_AUTO=0 overrides | new | NEEDS HARDWARE |
| PLE-TENSOR-GATHER | research switch: GPU reads of the mapped PLE table under -sm tensor | new | REWORK |
| PLE-UVA | Qwen4 PLE table in mapped pinned host memory, gathered on the GPU | opt-in | NEEDS HARDWARE |
| QWEN4-IDX-UNMIRROR | indexer cache of a layer on one device (devices alternate by layer) | opt-in | NEEDS HARDWARE |
| QWEN4-SPLIT-SHEXP | see 0179 | default-on | MERGE INTO 0179 |
| UP-33778 | normalize the MTP hidden input over the full hc*n_embd width | default-on | UPSTREAM REPLACED |
| upstream-27173 | meta per-graph subgraph plan cache (16 plans, per-uid shadows) | default-on | KEEP |

## Switches

Full rows in [switches.md](switches.md#meta).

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
