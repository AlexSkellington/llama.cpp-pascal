# indexer: QSA lightning indexer, hybrid index memory and sparse attention

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/indexer/` for CUDA code, `src/pascal/indexer/` for llama code, tests under `tests/pascal/indexer/`.

## Patches

From [registry/indexer.json](registry/indexer.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| indexer-score | pascal-indexer-score | QSA and Lightning Indexer score execution, vector and row kernels, and prefix bypass. | `GGML_CUDA_PASCAL_INDEXER_SCORE`, `GGML_CUDA_INDEXER_DP2A`, `GGML_CUDA_LP174`, `LLAMA_PASCAL_OFF=indexer-score` | yes | default-on |
| indexer-cache | pascal-indexer-cache | Precision selection for the separate sparse attention indexer key cache. | `LLAMA_PASCAL_INDEXER_CACHE`, `LLAMA_IDX_KV_TYPE`, `LLAMA_PASCAL_OFF=indexer-cache` | yes | default-on |
| indexer-storage | Indexer storage | Sparse row and mask management, pooled storage, placement and chunk scheduling. | `GGML_CUDA_PASCAL_INDEXER_STORAGE`, `LLAMA_PASCAL_OFF=indexer-storage` | yes | default-on |

Historical IDs and legacy probe aliases

- `indexer-score` owns `0173`, `0174`, `0174b`, `0174c`, `0252`, `QSA-PREFIX-BYPASS`
- `indexer-cache` owns `0253`
- `indexer-storage` owns `0171`, `0171b`, `0172`, `0172-live-tiles`, `0172b`, `0176`, `0176b`, `0176c`, `0176d`, `0186`, `IDX-POOLED-COMPACT`, `QWEN4-IDX-UNMIRROR`

## Switches

See the [category switch table](registry/indexer-switches.md).

| Switch | Modes | Unset |
|---|---|---|
| `GGML_CUDA_PASCAL_INDEXER_SCORE` | `off`, `fp32`, `fp32-stream`, `dp2a` | Existing FP32 scorer, or DP2A via `GGML_CUDA_INDEXER_DP2A=1` |
| `LLAMA_PASCAL_INDEXER_CACHE` | `off`, `iq4_nl`, `q8_0` | Inherit main K, with existing `LLAMA_IDX_KV_TYPE=q8_0` override |

The score switch covers the four-head, width-128 Pascal scorer with IQ4_NL
or Q8_0 keys. `off` selects the generic FP32 vector scorer for the batches
that would use the tuned row scorer. `fp32` allows the tuned IQ4_NL row
scorer where its existing gates apply. `dp2a` enables the INT16-query
scorer for one stream, up to four queries, and at least 1,024 keys with
the required layout and alignment. Ineligible calls use the existing
floating-point path. The score counters report DP2A or FP32 after the
corresponding dispatch and omit the generic path when the switch is off.
Larger batches and other devices retain their existing dispatch.

`fp32-stream` retains the same FP32 operations. For aligned IQ4_NL key
sweeps larger than the device-reported L2 size it selects streaming loads,
with or without the paged-KV mask skip. Small sweeps, indirect row lists,
unaligned keys and unavailable L2 telemetry keep cached reads. The mode
counter records `fp32-stream` only when the streaming specialization launches.

The cache switch only affects the indexer store when the main K cache is
IQ4_NL, the Qwen4 indexer has four heads of width 128, and all indexer
layers are offloaded to SM 6.1. `off` inherits main K. Record the cache
format after constructing a real cache; sizing-only contexts do not
increment that counter. The main K/V configuration and routing policy
are unchanged. Compact pooled storage and in-place scoring remain
independent because they alter layout and read routing separately from
cache precision.

Run paired legacy/unified configurations and check row scores, selected
top-k rows, Qwen4 KLD, and MTP acceptance. Include the four main-cache KV
combinations, graph capture, compact-store on/off, empty and resumed
contexts, decode and verification, and prompt batches. Exercise an
unsupported shape and a non-Pascal device to confirm fallback. Counters
describe host dispatch and graph capture; graph replay does not add a
host count.

## Status

- Layout: not moved yet (D5 waits for #67 to #70 to merge).

## DP2A indexer decode qualification

Set `GGML_CUDA_INDEXER_DP2A=1` for batches of up to four tokens, a
single stream and at least 1024 keys on SM 6.1. The indexer accepts
IQ4_NL and Q8_0 compressed keys. Set `LLAMA_IDX_KV_TYPE=q8_0` independently
to allocate Q8_0 keys for the Qwen4 indexer with IQ4_NL main keys
when all its layers are assigned to SM 6.1 devices.

```sh
nvcc -arch=sm_61 -std=c++17 -O3 --use_fast_math \
    -Iggml/include -Iggml/src -Iggml/src/ggml-cuda \
    tests/pascal/indexer/indexer-dp2a.cu -o test-indexer-dp2a
./test-indexer-dp2a
```

Stock Quadro P2200, four heads of width 128 and one query token.
Each table entry is the median of three operator measurements in
microseconds.

| Cache keys | Format | Baseline | DP2A |
|:--|:--|--:|--:|
| 4,096 | Q8_0 | 25.95 | 9.31 |
| 4,096 | IQ4_NL | 9.91 | 8.75 |
| 65,536 | Q8_0 | 377.23 | 341.54 |
| 65,536 | IQ4_NL | 119.88 | 113.19 |

```sh
for mode in 0 1 1 0 0 1; do
    GGML_CUDA_INDEXER_DP2A=$mode LLAMA_PASCAL_REPORT=1 \
        test-backend-ops perf -b CUDA0 -o LIGHTNING_INDEXER \
        -p 'hsk=128,nh=4,kv=(4096|65536),nb=1,ns=1,nm=1,type_K=(q8_0|iq4_nl)'
done
```

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `GGML_CUDA_PASCAL_INDEXER_STORAGE` (`off`, `auto`, `compact`). Compact pooled keys, shared generation marks and indexer-cache placement. compact requests compact storage when eligible.

Compact requests the existing compact-store allocation when its shape and capacity checks pass. Off uses the existing mirrored and per-context storage fallbacks. Sparse attention execution remains independent.
