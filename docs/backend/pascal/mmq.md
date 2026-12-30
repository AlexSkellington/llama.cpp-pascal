# mmq: Quantized mat-mat (MMQ) Pascal DP4A tiles and conversion

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/mmq/` for CUDA code, `src/pascal/mmq/` for llama code, tests under `tests/pascal/mmq/`.

## Fork-only files that move here

- `tests/pascal/mmq/wide.cu`
- `tests/pascal/mmq/opbench.cpp`

## Patches

From [registry/mmq.json](registry/mmq.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| mmq-tiles | pascal-mmq-tiles | Pascal dense and MoE matmul tile dimensions, launch shapes, and expert row scheduling. | `GGML_CUDA_PASCAL_MMQ_TILES`, `LLAMA_PASCAL_OFF=mmq-tiles` | yes | default-on |
| mmq-lowbit | pascal-mmq-lowbit | Pascal DP4A matmul kernels for low-bit K and IQ formats, including packing and row loaders. | `GGML_CUDA_PASCAL_MMQ_LOWBIT`, `LLAMA_PASCAL_OFF=mmq-lowbit` | yes | default-on |
| mmq-arithmetic | pascal-mmq-arithmetic | Prefill activation preparation, floating-point arithmetic, and INT16-by-INT8 matrix paths. | `GGML_CUDA_PASCAL_MMQ_ARITHMETIC`, `LLAMA_PASCAL_OFF=mmq-arithmetic` | yes | default-on |

Historical IDs and legacy probe aliases

- `mmq-tiles` owns `0013`, `0032`, `0068`, `0070`, `0118`, `0210`, `0214`, `0227`, `kt-prefill`, `pf-moe-jwide`, `q4i128`, `row-innermost`
- `mmq-lowbit` owns `0211`, `0211-rows`, `0212`, `0216`, `0228`, `0229`, `IQ4XS-WIDE`
- `mmq-arithmetic` owns `0221`, `lab-mmq-pack`, `0232`, `0233`

## Switches

See the [category switch table](registry/mmq-switches.md).

- `GGML_CUDA_ALEX_C_T_SPLIT` (1): Split MUL_MAT launches with fewer tiles than SMs into equal K ranges on Pascal (Alex_C.T)
- `GGML_CUDA_KTP_MMQ_Q5` (1): kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize
- `GGML_CUDA_KTP_MMQ_Q6` (1): kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize
- `GGML_CUDA_KTP_MMQ_Q8` (1): kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize
- `GGML_CUDA_KTP_MOE_PAIR` (on (=0 off)): kt-prefill: pair adjacent MUL_MAT_ID launches on sm_61
- `GGML_CUDA_KTP_QUANT` (1): kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize
- `GGML_CUDA_LAB_MMQ_PACK` (0): GGML_CUDA_LAB_MMQ_PACK prefill matmul pairs sharing one Q8_1 pack
- `GGML_CUDA_LP0068` (1): MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE)
- `GGML_CUDA_MMQ_ROW_INNERMOST` (1): Row-innermost MoE MMQ grid order (PascalForge P1)
- `GGML_CUDA_PASCAL_IQ4_WIDE` (off (=1 on)): opt-in: wider IQ4_XS to F16/F32 dequantization on sm_61 (Strata-derived, MIT notice kept)
- `GGML_CUDA_PF_MOE_JWIDE` (0): pf-moe-jwide: widen MoE MMQ J target 1.5x on sm_61
- `KTP_QUANT_NT` (4 (build-time)): kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize
- `LP70_IQ4_JMAX` (32 (build-time)): 0068 extended to IQ4_XS
- `LP70_IQ4_NT/OCC/I/JMAX` (128/3/64/32 (build-time)): MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE)

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/mmq/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Experimental L2 and SM tuning

Set `GGML_CUDA_PASCAL_L2_TUNING=1` for A/B qualification. The planner uses
the CUDA-reported L2 size and SM count, reserving half of L2 as a working
budget. Baseline policies apply when unset, on non-Pascal, or on virtual
shares of a card.

- Dense MMQ applies a bounded footprint penalty to the existing
  occupancy and tail-wave cost. MoE can group consecutive row tiles
  within the estimated L2 budget. Row bands preserve the original
  output ownership, including the tail band, empty expert tiles and
  per-tile accumulation.
- Packed-cache attention uses actual active blocks per SM to cap
  the narrow long-context split search at one or two waves, depending
  on whether the effective KV working set fits the budget.
  Compare output tolerances at matched cache format and context:
  a different split can change FP32 reduction order.
- Aligned, unmasked sequential IQ4_NL indexer scans larger than L2
  have a streaming-load variant. Indirect row lists retain caching.
- MMVQ weights use format-specific packed loaders, including
  potentially unaligned subwords. Apply cache qualifiers only once
  the hot shapes and memory instructions are known. The collective
  grids use vector/packet work size and peer transport rather than
  the MMQ wave model. They are unmodified in this candidate.

Record detected L2 and SM count, actual launches, cache-sector hit rates
where counters are available, output differences, allocation size and
matched throughput. Include one smaller Pascal GPU if available, as well
as stock-clock P5000 and P6000. Report estimated bytes separately from
measured physical traffic.
