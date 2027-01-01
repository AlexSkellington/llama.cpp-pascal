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
- Edge tiles (rows not a multiple of 128, or the small 64-row tiles): on SM 6.1 their loaders clamp only the source row and load up to 8 rows at a time where the registers are full (`ggml_cuda_mmq_x_part`), so the sums stay in registers. The full tiles keep their code. Not timed on a card yet.
- Full tiles: the last kernels with a stack frame (Q1_0 and Q2_0 with 64 columns, Q5_K and Q6_K with 128 and TQ1_0 tiled with 8) keep the constant part of a row apart from the row of the thread on SM 6.1 (`ggml_cuda_mmq_split_rows`), and the split K kernels of Q5_K keep `kbc_stop` in shared memory. Also covers the Q5_K edge tile with 128 columns. All other kernels keep their code. Not timed on a card yet.
