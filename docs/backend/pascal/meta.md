# meta: Tensor-split meta backend: placement, split rules, staging, launch, plan cache

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/meta/` for CUDA code, `src/pascal/meta/` for llama code, tests under `tests/pascal/meta/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/lp169.cu`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0004 | mask-padding-only-when-needed | no-cache attention: pad the mask only for head size >= 512; skip ggml_pad of K/V when n_kv_pad == 0 | `LLAMA_PASCAL_OFF=0004` | yes | default-on |
| 0006 | cuda-graphs-on-pascal | CUDA graphs enabled on Pascal (cut-off Volta -> Pascal) | `LLAMA_PASCAL_OFF=0006` | yes | default-on |
| 0007 | split-state-cache-refresh | split-state cache: a tensor whose bytes changed refreshes only its own entry when its split state is unchanged | `LLAMA_PASCAL_OFF=0007` | yes | default-on |
| 0057 |  | split-state cache as unordered_map, single lookup, GGML_BACKEND_META_MAX_DEVICES 16->4 | - | - | build-time |
| 0090 | prefill-overlap | split-overlap lanes: two meta backends alternate ubatches >=64 tokens so one AllReduce overlaps the other's compute (meta part: lane events/state-touch waits) | `LLAMA_PASCAL_ON=0090` | yes | opt-in |
| 0120 | fast-single-row-copy | single-row get/set of per-head split tensors: one strided copy per GPU and segment | `LLAMA_PASCAL_OFF=0120` | yes | default-on |
| 0150 | even-segment-split | split granularity that splits a segment evenly (Inkling 1152 = 9x128) | `LLAMA_LP150`, `LLAMA_PASCAL_OFF=0150` | yes | default-on |
| 0153 | split-output-head-views | VIEW that trims the tail of an axis-0 split keeps exact per-device sizes; model side: Inkling output head split again instead of mirrored | `LLAMA_LP153`, `LLAMA_PASCAL_OFF=0153` | yes | default-on |
| 0153c |  | per-device strides for exact padding-trim views | - | - | part of 0153 |
| 0157 | prefill-overlap-with-host-table | split overlap (0090) allowed with input-layer tensor overrides (PLE table on CPU) | `LLAMA_PASCAL_OFF=0157` | yes | default-on |
| 0169 | deferred-small-uploads | deferred upload of small mirrored compute-buffer inputs: staged on the host, one DMA per GPU into a VRAM staging ring at the next meta graph_compute, one scatter kernel per GPU. Only inputs up to GGML_META_LP169_MAX; a direct write flushes staged ones only on range overlap. An upload takes only the bytes it needs from the ring, a flush waits only for the uploads in the bytes it reuses. The scheduler does not wait for the previous graph before such an input, because the upload runs on the streams of that graph | `GGML_META_LP169`, `GGML_META_LP169_MAX`, `LLAMA_PASCAL_OFF=0169` | yes | default-on |
| 0169d |  | a wait for a device costs nothing when nothing was queued since the last one, and does not flush the staged inputs | `LLAMA_PASCAL_OFF=0169d` | yes | part of 0169 |
| 0170 | parallel-gpu-launch | concurrent per-device graph launch: worker threads launch devices 1.. while main thread launches device 0. Prompt graphs without outputs go to one launch thread in order, so the caller prepares the next graph while the device queues are full. | `GGML_META_LP170`, `GGML_META_LP170_SPIN_US`, `GGML_META_LP170_QUEUE`, `LLAMA_PASCAL_OFF=0170` | yes | default-on |
| 0170b | gpu-thread-runs-whole-graph | GGML_META_LP170=3: each device thread enqueues its whole sequence including its half of every lp0029 AllReduce | `GGML_META_LP170` | yes | part of 0170 |
| 0170c |  | mode 3 spin barrier after each AllReduce half (fixes the 0170b lazy-module-load deadlock) | - | - | part of 0170b |
| 0170d |  | GGML_META_LP170 default 2 | - | - | part of 0170 |
| 0170e |  | launch threads only for decode-sized graphs (first AllReduce tensor <= GGML_META_LP170_MAX_NE) | `GGML_META_LP170_MAX_NE` | - | part of 0170 |
| 0179 | split-shared-expert | split the Qwen4 shared expert across devices (gate/up rows, down columns) instead of mirroring | `LLAMA_QWEN4_SPLIT_SHEXP`, `LLAMA_SPLIT_SHEXP`, `LLAMA_PASCAL_OFF=0179` | yes | default-on |
| 0180 | split-override-and-report | LLAMA_SPLIT_FORCE regex override + split report at load | `LLAMA_SPLIT_FORCE`, `LLAMA_SPLIT_REPORT`, `LLAMA_PASCAL_OFF=0180` | yes | default-on |
| 0185b |  | plan-by-graph relabels only buffers the graph uses now (fix use of freed buffers) | `GGML_META_PLAN_BY_GRAPH` | - | part of 0185 |
| 0187e | refuse-oversized-buffers | meta buffer type: min free memory of its devices; failed simple allocation returns NULL instead of aborting | `LLAMA_LP0187E_LOG`, `LLAMA_PASCAL_OFF=0187e` | yes | default-on |
| 0188 | shared-compute-arena | shared compute arena: schedulers whose graphs never overlap borrow one set of compute buffers (ggml-alloc/sched part) | `LLAMA_LP0188`, `LLAMA_PASCAL_OFF=0188` | yes | default-on |
| 0188b | no-recursion-in-split-state | resolve split-state sources iteratively (no unbounded recursion after a cache clear) | `LLAMA_PASCAL_OFF=0188b` | yes | default-on |
| P6000-SPLIT | split-by-total-memory | -sm tensor splits by total memory when the GPUs differ by more than 1/16 (P5000 + P6000); -ts or LLAMA_SPLIT_TENSOR_AUTO=0 overrides | `LLAMA_SPLIT_TENSOR_AUTO`, `LLAMA_PASCAL_OFF=P6000-SPLIT` | yes | new |
| PLE-TENSOR-GATHER | gpu-reads-of-host-table | research switch: GPU reads of the mapped PLE table under -sm tensor | - | - | not merged |
| PLE-UVA | direct-host-table-reads | Per-layer embedding table (Qwen4) read by the GPUs straight from host memory: the file mapping is pinned in place and each GPU gathers its rows. Same result bits. Off by default: the table (22 GB) stays locked in RAM while the model is loaded. | `LLAMA_QWEN4_PLE_UVA`, `LLAMA_PLE_UVA`, `LLAMA_PASCAL_ON=PLE-UVA` | yes | opt-in |
| QWEN4-IDX-UNMIRROR | indexer-cache-on-one-gpu | indexer cache of a layer on one device (devices alternate by layer) | `LLAMA_QWEN4_IDX_UNMIRROR`, `LLAMA_SPLIT_LADDER`, `LLAMA_PASCAL_ON=QWEN4-IDX-UNMIRROR` | yes | opt-in |
| QWEN4-SPLIT-SHEXP |  | see 0179 | `LLAMA_QWEN4_SPLIT_SHEXP`, `LLAMA_SPLIT_SHEXP` | - | part of 0179 |
| UP-33778 | mtp-input-full-width | normalize the MTP hidden input over the full hc*n_embd width | - | - | in upstream |
| upstream-27173 | subgraph-plan-cache | meta per-graph subgraph plan cache (16 plans, per-uid shadows) | `LLAMA_PASCAL_OFF=upstream-27173` | yes | default-on |
| 0234 | meta-bcast-pass | Alex_C.T: opt-in pre-allocation broadcast pass (graph_optimize) in the meta backend (LLAMA_META_BCAST_PASS=1). Walks each graph split before allocation to flag one-device tensors that meet split or partial sources with GGML_TENSOR_FLAG_BCAST so they compute on their device and broadcast instead of aborting load. Off by default; production placement rules remain unchanged. | `LLAMA_META_BCAST_PASS`, `LLAMA_PASCAL_ON=0234` | yes | opt-in |
| 0236 | keep-reserved-graph-plans | Alex_C.T: the scheduler keeps the allocation plans of up to 4 reserved graphs (prompt, decode, draft step). A graph with other nodes, for example a prompt ubatch without outputs, replaced the worst-case plan, and the next graph was planned again at its own small size and once more each time it grew. Now the reserved plan is used again when it fits. Same buffers, no other kernels. Also reserves the draft step (1 + n_rs_seq tokens per sequence). | `LLAMA_PASCAL_OFF=0236` | yes | default-on |
| 0239 | draft-reads-on-devices | Alex_C_T: events for the meta backend, one per device, and an MTP draft that reads the target's hidden rows on the devices under tensor split. While a prompt is read, the draft gets the rows of one ubatch as soon as the next ubatch is queued, inside the target decode, and waits for them on the device. The last row stays there for the next ubatch. Before, every row went through host memory, and the devices ran dry after every prompt batch and at every restore point. Same tokens and rows for the draft. Prompt ubatches of at least 64 text tokens without outputs only, whose draft graphs hold no all-reduce (see 0200). The rows of batches below 64 tokens (draft verification) go to the host with the other outputs. | `LLAMA_PASCAL_OFF=0239` | yes | default-on |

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
