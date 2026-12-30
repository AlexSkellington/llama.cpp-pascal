# indexer: QSA lightning indexer, hybrid index memory and sparse attention

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/indexer/` for CUDA code, `src/pascal/indexer/` for llama code, tests under `tests/pascal/indexer/`.

## Patches

From [registry/indexer.json](registry/indexer.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| indexer-score | pascal-indexer-score | Select the generic FP32 scorer, the tuned FP32 scorer or the optional DP2A row scorer for eligible Pascal indexer operations. | `GGML_CUDA_PASCAL_INDEXER_SCORE`, `GGML_CUDA_INDEXER_DP2A`, `GGML_CUDA_LP174`, `LLAMA_PASCAL_OFF=indexer-score` | yes | default-on |
| indexer-cache | pascal-indexer-cache | Select IQ4_NL or Q8_0 for eligible Qwen4 indexer key stores independently of their IQ4_NL attention cache. | `LLAMA_PASCAL_INDEXER_CACHE`, `LLAMA_IDX_KV_TYPE`, `LLAMA_PASCAL_OFF=indexer-cache` | yes | default-on |
| 0171 | key-pool-marks-in-memory | k-pool mark generations kept in the memory (one vector per idx cache), not rebuilt per batch; the padded entries look for free rows only in the part of the memory that must hold one, not in a flag table of every cell | `LLAMA_LP171`, `LLAMA_PASCAL_OFF=0171` | yes | default-on |
| 0171b |  | diagnostic LLAMA_LP171=0: old per-context marks for an A/B in one binary | `LLAMA_LP171` | - | diagnostic-only |
| 0172 | skip-dead-attention-tiles | sparse (QSA, n_kv_max>0) masks: per-(query tile, 32-cell) live flags and the DP4A kernels skip dead KV tiles (bit-exact) | `GGML_CUDA_LP172`, `LLAMA_PASCAL_OFF=0172` | yes | default-on |
| 0172-live-tiles |  | named work: 0172 sparse-mask live tiles in the DP4A kernels | `GGML_CUDA_LP172` | - | part of 0172 |
| 0172b |  | declare the live-tile pool buffer before dst_tmp (VMM pool frees LIFO) | - | - | part of 0172 |
| 0173 | score-key-pools-in-place | QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnostics | `LLAMA_LP173`, `LLAMA_LP173_MTP`, `LLAMA_LP173_DEP`, `LLAMA_PASCAL_OFF=0173` | yes | default-on |
| 0174 | small-batch-indexer | small-batch lightning indexer over IQ4_NL k-pool rows, one key per thread, bit-exact | `GGML_CUDA_LP174`, `LLAMA_PASCAL_OFF=0174` | yes | part of indexer-score |
| 0174b |  | one token per block + smaller blocks for short contexts | - | - | archived |
| 0174c |  | back to one block per key range with token loop, 8-byte row loads, from 1024 pools up | - | - | part of 0174 |
| 0176 | indexer-per-chunk | QSA scores/selects/attends per token chunk inside a large ubatch | `LLAMA_QSA_CHUNK`, `LLAMA_QSA_CHUNK_KV`, `LLAMA_PASCAL_ON=0176` | yes | opt-in |
| 0176b |  | chunks only for single-stream ubatches | - | - | part of 0176 |
| 0176c |  | chunks only at short KV (LLAMA_QSA_CHUNK_KV) | `LLAMA_QSA_CHUNK_KV` | - | part of 0176 |
| 0176d |  | QSA chunks opt-in (default 0) | `LLAMA_QSA_CHUNK` | - | part of 0176 |
| 0186 | skip-dead-tiles-in-prompts | sparse masks keep the 0172 live tiles for prompt ubatches >= 1024 rows (they used to lose to the dense KV_max scan) | `GGML_CUDA_LP0186`, `LLAMA_PASCAL_OFF=0186` | yes | default-on |
| IDX-POOLED-COMPACT | compact-key-pools | LLAMA_IDX_POOLED_COMPACT: pooled indexer keys in a per-layer store with one row per pool | `LLAMA_IDX_POOLED_COMPACT`, `LLAMA_PASCAL_ON=IDX-POOLED-COMPACT` | yes | opt-in |
| QSA-PREFIX-BYPASS | indexer-bypass-short-context | upstream PR #33873: skip the QSA indexer while every live pool fits in top-k | `LLAMA_QSA_PREFIX_BYPASS`, `LLAMA_PASCAL_ON=QSA-PREFIX-BYPASS` | yes | opt-in |

## Switches

See the [category switch table](registry/indexer-switches.md).

| Switch | Modes | Unset |
|---|---|---|
| `GGML_CUDA_PASCAL_INDEXER_SCORE` | `off`, `fp32`, `dp2a` | Existing FP32 scorer, or DP2A via `GGML_CUDA_INDEXER_DP2A=1` |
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
