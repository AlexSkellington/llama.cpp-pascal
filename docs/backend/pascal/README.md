# Pascal fork layout (D5): move plan and category pages

The layout plan the issue 62 review asked for: the switch table, one page per category, and where each file goes.
The moves are under way (D5 batches 1 to 3); each one is behaviour-neutral.

## Status

- **Registry:** [Category switches](switches.md) link to the JSON-backed switch tables. The root catalogs
  retain metadata and empty compatibility arrays. Use `scripts/pascal/registry.py --combined` for the full view.
- Each consolidated subsystem lists its historical IDs. Existing switches and implemented probe IDs still
  address their original paths. A group without a mode selector does not introduce a new runtime switch.
- PLE placement and table reads are recorded under `meta`. PLE convolution is recorded under `hc`.
- **Moves:** batches 1 and 2 moved the fork-only files; batch 3 moves fork-only blocks of 40+ lines out of upstream
  files into `pascal/<category>/` fragments, each included at its old position and moved verbatim. The `tests/pascal-62`
  tools and the qwen shapes driver now live in `tests/pascal/` and `scripts/pascal/`.

## Arithmetic on sm_61

Kernels for Pascal compute with these four only:

| Arithmetic | For |
|---|---|
| DP4A (int8 x int8) | everything INT8: every matmul and attention, the default |
| DP2A (int16 x int8) | INT16 only: the same places where int8 activations are measurably too coarse. Never for INT8 work |
| FP32 | what has no integer path: softmax, norms, scales, rotations, sampling |
| INT32 multiply-add | integer sums and index arithmetic around them |

No F16, BF16 or FP8 arithmetic: values stored in such a format are converted first. When a merge brings a kernel that computes in
another format, port it or keep ours on sm_61.

`scripts/pascal/rule_check.py BUILD_DIR` checks both arithmetic and register spills on the machine code of a build (`cuobjdump`, no card needed) and the CUDA job runs it on
every pull request that touches the backend. It fails when an active kernel computes in FP64 or F16, uses another SIMD integer instruction, holds an
opcode the script does not know, or spills registers or local arrays to local memory (`STACK > 0` or `LOCAL > 0`). [rule-check.json](rule-check.json) lists the known breaks. It is empty and should stay empty
(`--update` after a fix). `--list` prints every breaking kernel with its opcodes or spill bytes and length. Not breaks:

- loading and storing F16 (`F2F` between F16 and F32), and 64-bit addresses, which are pairs of INT32 instructions;
- BF16 and FP8 values: sm_61 has no opcode for them, they are converted with shifts and computed in FP32, so the machine code cannot show them;
- unreachable `NO_DEVICE_CODE` trap stubs (`BPT.TRAP` with no `LDL` or `EXIT`), which only format a `printf` error frame before trapping;
- 64-bit integer divisions and matmul or attention kernels without DP4A or DP2A: `--notes` counts them, but they do not fail the check.

### Zero register spills

Every active `sm_61` kernel in the fork (both new patches and edits to existing patches or upstream merges) must compile with `STACK:0` and `LOCAL:0`. Register spills route live values through local memory (L1/L2/VRAM), hurting both latency and cache capacity on Pascal cards. Keep `rule-check.json` free of `spill` rows; if an upstream merge or new patch introduces a spill, eliminate it (tighten live ranges, bound unrolling, or adjust launch bounds) before merging.

Which part of a model runs on what: start the server with `GGML_CUDA_KERNEL_REPORT=/tmp/kernels`, use the model (a long prompt, an image, an
answer with drafts), then `python3 scripts/pascal/rule_check.py BUILD_DIR --ran /tmp/kernels.*`. It names every part outside the rule and
every matrix that runs without DP4A or DP2A, and what ran on the processor. With `--list`, one line per part: the tensor and its format, what its
kernel computes with, and the kernel.

## A new build must not change the output

`scripts/pascal/output_check.py` compares an old and a new build on every model of a config file (the same file as for `ab_bench.py`) and stops at the
first word whose text or probability is not the same to the last bit:

- `output_check.py check.json --out DIR`: the words check. Run it for every kernel change, a few minutes per model.
- `output_check.py check.json --out DIR --steps long`: the long context test with `ctx-kld` (`cmake --build BUILD --target ctx-kld`). KLD per depth against
  16-bit K and V, 24 hidden numbers, and the same K/V type on both builds bit by bit. Can take hours at the full context.

Exit code 0: no difference. 1: a difference, a missed number or a failed run. 2: could not run. 3: the old build does not repeat its own answer, so
the difference says nothing about the new one.

## Target layout

- CUDA code: `ggml/src/ggml-cuda/pascal/<category>/`. Upstream files (`mmvq.cu`, `fattn-tile.cuh`, `ggml-cuda.cu` and the rest) keep thin hooks such as `if (pascal::try_X(...)) return;`.
- llama code: `src/pascal/<category>/`, `common/pascal/<category>/`. `llama-context.cpp` and `common.cpp` keep hooks.
- Tests: `tests/pascal/<category>/`; shared tools (`check.py`, `replay.py`) in `tests/pascal/tools/`.
- Docs: one page per category in this folder; the issue 62 audit files stay in [../pascal-62](../pascal-62/README.md).
- New kernels use the `alexct_` prefix and credit "Alex_C.T"; kernels that already exist keep their names, so the SASS of each move compares equal. Third-party licenses (Strata MIT, SageAttention) move with their files.

## Categories

| category | what it holds | subsystem entries | switches | fork-only files | page |
|---|---|---|---|---|---|
| `mmvq` | Quantized mat-vec (MMVQ, MMVF) launch shapes, tables and vec-dot widths | 4 | 24 | 3 | [mmvq.md](mmvq.md) |
| `mmq` | Quantized mat-mat (MMQ) Pascal DP4A tiles and conversion | 3 | 18 | 1 | [mmq.md](mmq.md) |
| `fattn` | Flash attention: DP4A prefill and decode tiles, pre-passes, kernel choice, attention allocator | 5 | 28 | 24 | [fattn.md](fattn.md) |
| `fusion` | CUDA graph fusions (norm, gate, Q8 sharing, KD/KTP fusions, element-wise ops) | 3 | 25 | 1 | [fusion.md](fusion.md) |
| `allreduce` | Peer-to-peer all-reduce and host waits between the two GPUs | 3 | 16 | 0 | [allreduce.md](allreduce.md) |
| `sampling` | Sampling on the devices and on the host | 2 | 8 | 4 | [sampling.md](sampling.md) |
| `indexer` | QSA lightning indexer, hybrid index memory and sparse attention | 3 | 15 | 0 | [indexer.md](indexer.md) |
| `gdn` | Gated delta net (linear attention) kernels and graph | 1 | 5 | 0 | [gdn.md](gdn.md) |
| `hc` | Hyper-connection (HC) fusions | 1 | 5 | 0 | [hc.md](hc.md) |
| `ple` | Per-layer embedding (PLE) table placement and reads | 0 | 0 | 2 | [ple.md](ple.md) |
| `meta` | Tensor-split meta backend: placement, split rules, staging, launch, plan cache | 4 | 22 | 1 | [meta.md](meta.md) |
| `fit` | Memory fit: KV plan, shared KV pool, decode slots, padding | 3 | 26 | 5 | [fit.md](fit.md) |
| `load` | Reading model files straight from disk to the GPUs | 1 | 6 | 0 | [load.md](load.md) |
| `ubatch` | Adaptive ubatch and the per-card ubatch speed table | 1 | 9 | 4 | [ubatch.md](ubatch.md) |
| `spec` | Speculative decoding: MTP chain, draft length, placement, sync | 3 | 20 | 1 | [spec.md](spec.md) |
| `server` | Server: batching, prompt cache, checkpoints, disk cache | 2 | 13 | 1 | [server.md](server.md) |
| `mtmd` | Multimodal projector split and reservation | 1 | 2 | 1 | [mtmd.md](mtmd.md) |
| `diag` | Diagnostics and traces (off by default) | 2 | 32 | 0 | [diag.md](diag.md) |
| `other` | Not yet placed | 1 | 0 | 0 | [other.md](other.md) |

The registry groups 273 historical rows into 40 subsystem entries, alongside the three existing all-reduce entries. The category tables retain every historical ID.

## Fork-only files: where each one goes

| file | category | new path |
|---|---|---|
| `ggml/src/ggml-cuda/pascal-attention-policy.h` | fattn | `ggml/src/ggml-cuda/pascal/fattn/pascal-attention-policy.h` |
| `ggml/src/ggml-cuda/sage-attn.cu` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sage-attn.cu` |
| `ggml/src/ggml-cuda/sage-attn.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sage-attn.cuh` |
| `ggml/src/ggml-cuda/sageattention/LICENSE` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/LICENSE` |
| `ggml/src/ggml-cuda/sageattention/README.md` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/README.md` |
| `ggml/src/ggml-cuda/sageattention/attn.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/attn.cuh` |
| `ggml/src/ggml-cuda/sageattention/attn_fp8.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/attn_fp8.cuh` |
| `ggml/src/ggml-cuda/sageattention/attn_utils.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/attn_utils.cuh` |
| `ggml/src/ggml-cuda/sageattention/cp_async.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/cp_async.cuh` |
| `ggml/src/ggml-cuda/sageattention/math.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/math.cuh` |
| `ggml/src/ggml-cuda/sageattention/mma.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/mma.cuh` |
| `ggml/src/ggml-cuda/sageattention/numeric_conversion.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/numeric_conversion.cuh` |
| `ggml/src/ggml-cuda/sageattention/permuted_smem.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sageattention/permuted_smem.cuh` |
| `ggml/src/ggml-cuda/sol-attn.cu` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sol-attn.cu` |
| `ggml/src/ggml-cuda/sol-attn.cuh` | fattn | `ggml/src/ggml-cuda/pascal/fattn/sol-attn.cuh` |
| `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kiq4_nl.cu` | fattn | `ggml/src/ggml-cuda/pascal/fattn/instances/fattn-tile-lp111-kiq4_nl.cu` |
| `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq4_0.cu` | fattn | `ggml/src/ggml-cuda/pascal/fattn/instances/fattn-tile-lp111-kq4_0.cu` |
| `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq4_1.cu` | fattn | `ggml/src/ggml-cuda/pascal/fattn/instances/fattn-tile-lp111-kq4_1.cu` |
| `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq5_0.cu` | fattn | `ggml/src/ggml-cuda/pascal/fattn/instances/fattn-tile-lp111-kq5_0.cu` |
| `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq5_1.cu` | fattn | `ggml/src/ggml-cuda/pascal/fattn/instances/fattn-tile-lp111-kq5_1.cu` |
| `ggml/src/ggml-cuda/template-instances/fattn-tile-lp111-kq8_0.cu` | fattn | `ggml/src/ggml-cuda/pascal/fattn/instances/fattn-tile-lp111-kq8_0.cu` |
| `tests/pascal-62/pair.cu` | fattn | `tests/pascal/fattn/pair.cu` |
| `tests/test-fattn-v8t-masked.cpp` | fattn | `tests/pascal/fattn/test-fattn-v8t-masked.cpp` |
| `tests/test-pascal-policy.cpp` | fattn | `tests/pascal/fattn/test-pascal-policy.cpp` |
| `common/kv-pool-fit.h` | fit | `common/pascal/fit/kv-pool-fit.h` |
| `src/llama-decode-reserve.h` | fit | `src/pascal/fit/llama-decode-reserve.h` |
| `tests/test-decode-reserve.cpp` | fit | `tests/pascal/fit/test-decode-reserve.cpp` |
| `tests/test-kv-pool-fit.cpp` | fit | `tests/pascal/fit/test-kv-pool-fit.cpp` |
| `tools/server/tests/unit/test_kv_pool_sched.py` | fit | `tools/server/tests/unit/test_kv_pool_sched.py (stays: the server test runner looks there)` |
| `ggml/src/ggml-cuda/kd-fuse.cuh` | fusion | `ggml/src/ggml-cuda/pascal/fusion/kd-fuse.cuh` |
| `ggml/src/ggml-cuda/lp169.cu` | meta | `ggml/src/ggml-cuda/pascal/meta/lp169.cu` |
| `tests/pascal-62/wide.cu` | mmq | `tests/pascal/mmq/wide.cu` |
| `ggml/src/ggml-cuda/mmvq-autotune.h` | mmvq | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-autotune.h` |
| `ggml/src/ggml-cuda/mmvq-moe-tune.h` | mmvq | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-moe-tune.h` |
| `ggml/src/ggml-cuda/mmvq-q40-tune.h` | mmvq | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-q40-tune.h` |
| `tools/mtmd/mtmd-pool-reserve.h` | mtmd | `tools/mtmd/mtmd-pool-reserve.h (stays, next to its tool)` |
| `tests/test-cuda-host-mapped.cpp` | ple | `tests/pascal/ple/test-cuda-host-mapped.cpp` |
| `tests/test-get-rows-raw.cpp` | ple | `tests/pascal/ple/test-get-rows-raw.cpp` |
| `ggml/src/ggml-cuda/lp137.cu` | sampling | `ggml/src/ggml-cuda/pascal/sampling/lp137.cu` |
| `ggml/src/ggml-cuda/lp140.cu` | sampling | `ggml/src/ggml-cuda/pascal/sampling/lp140.cu` |
| `ggml/src/ggml-cuda/sampling-device.cuh` | sampling | `ggml/src/ggml-cuda/pascal/sampling/sampling-device.cuh` |
| `src/llama-lp140.h` | sampling | `src/pascal/sampling/llama-lp140.h` |
| `tests/test-chat-tool-injection.cpp` | server | `tests/pascal/server/test-chat-tool-injection.cpp` |
| `common/speculative-window.h` | spec | `common/pascal/spec/speculative-window.h` |
| `tests/pascal-62/check.py` | tools | `tests/pascal/tools/check.py` |
| `tests/pascal-62/replay.py` | tools | `tests/pascal/tools/replay.py` |
| `src/llama-ub-profile.h` | ubatch | `src/pascal/ubatch/llama-ub-profile.h` |
| `tests/pascal-62/test_ub_calibrate.py` | ubatch | `tests/pascal/ubatch/test_ub_calibrate.py` |
| `tests/pascal-62/ub_calibrate.py` | ubatch | `tests/pascal/ubatch/ub_calibrate.py` |
| `tests/test-ub-profile.cpp` | ubatch | `tests/pascal/ubatch/test-ub-profile.cpp` |

## Upstream files that keep hooks

These stay where upstream has them. The fork code inside moves out category by category, and each site becomes a call into the category folder. Counts are `local patch` markers in the merged tree; categories come from the ledger file references.

| file | local patch markers | categories that touch it |
|---|---|---|
| `src/llama-context.cpp` | 127 | fit (28), sampling (20), spec (17), ubatch (17), server (10), meta (3), indexer (1), diag (1) |
| `ggml/src/ggml-cuda/mmq-config-pascal-dp4a.cuh` | 69 | mmq (3) |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 64 | allreduce (25), diag (6), meta (4), mmvq (4), fusion (2), server (2), mmq (2), hc (1) |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | 60 | fattn (81), diag (6), indexer (2) |
| `ggml/src/ggml-cuda/mmvq.cu` | 57 | mmvq (63), fusion (5), hc (1) |
| `ggml/src/ggml-backend-meta.cpp` | 53 | meta (44), diag (4), allreduce (2), fusion (1) |
| `tools/server/server-context.cpp` | 49 | server (14), sampling (6), spec (5), fit (5), mtmd (1), meta (1) |
| `src/llama-context.h` | 31 | fit (4), sampling (2), spec (1), ubatch (1) |
| `common/sampling.cpp` | 24 | sampling (15) |
| `ggml/src/ggml-cuda/mmq.cu` | 24 | mmq (10) |
| `ggml/src/ggml-cuda/mmq.cuh` | 24 | mmq (8) |
| `tools/server/server-task.cpp` | 20 | sampling (1) |
| `ggml/src/ggml-cuda/fusion.cu` | 16 | fusion (11), gdn (3), mmvq (2), hc (2) |
| `common/common.cpp` | 13 | fit (9) |
| `tools/server/server-task.h` | 12 | sampling (1) |
| `src/llama-model.cpp` | 11 | meta (13), spec (2) |
| `common/speculative.cpp` | 9 | spec (24), fit (1) |
| `common/common.h` | 8 | fit (4), server (3), spec (1) |
| `ggml/src/ggml-cuda/lightning-indexer.cu` | 8 | indexer (4) |
| `common/arg.cpp` | 7 | fit (4), spec (3), server (2), meta (1), ubatch (1) |
| `ggml/src/ggml-alloc.c` | 7 | meta (1) |
| `ggml/src/ggml-cuda/norm.cu` | 7 | fusion (5), hc (1) |
| `src/models/qwen4exp.cpp` | 7 | indexer (10), meta (4), spec (3), fit (1) |
| `tools/server/server-schema.cpp` | 7 | sampling (2) |
| `ggml/src/ggml-cuda/fattn-common.cuh` | 6 | fattn (7), indexer (7), diag (2) |
| `src/llama-kv-cache.cpp` | 6 | fit (5), ubatch (1) |
| `tools/mtmd/mtmd.cpp` | 6 | sampling (1) |
| `ggml/src/ggml-cuda/gated_delta_net.cu` | 5 | gdn (3) |
| `ggml/src/ggml-cuda/unary.cu` | 5 | fusion (2) |
| `src/llama-memory-hybrid-idx.cpp` | 5 | indexer (6), fit (3), ubatch (2) |
| `src/models/qwen35.cpp` | 5 | spec (3) |
| `src/models/qwen35moe.cpp` | 5 | spec (3) |

## Order of the PRs

One category per PR, each behavior-neutral, after #67 to #70 have merged.

1. **Switch registry** (code): `switches.h` from [switches-draft.json](switches-draft.json), each `getenv` becomes a lookup, `--list-pascal-switches`, generated `switches.json` plus a test that every name and default matches this table.
2. **Small categories first:** `hc`, `gdn`, `mtmd`, `ubatch`, `allreduce`, `sampling`, `indexer`.
3. **`fusion`, then `meta`.**
4. **`mmq`, `mmvq`, `fattn`** (largest, with the template instances).
5. **llama side:** `fit`, `spec`, `server`, then `diag`.
6. **Tests and docs** move with their category; the last PR moves `tests/pascal-62` leftovers and the shared tools.

D6 consolidation (the ledger dispositions) and D7 Strata ports land inside this layout afterwards, one category at a time.

## How each move is shown neutral

- CPU build and `test-llama-archs` give the same results; the CUDA objects compile for sm_61 without new warnings.
- `cuobjdump -sass` of each moved kernel is the same before and after.
- The switch table test shows the same names and defaults.
- GPU gate (the reviewing session): fresh-slot bit-identity on Qwen4, Qwen3.6 and Qwen3.8, the slot-reuse check, and a speed A/B.

## Open points

- `ple`: its switches come with #71, which stays a draft; the page fills in if #71 merges.
- 42 switch rows were not in the ledger and were read from the code (source column of switches.md). They need a look before `switches.h` copies them.
- The kernel that credits another fork waits until that fork's license is confirmed (review note on D7).
