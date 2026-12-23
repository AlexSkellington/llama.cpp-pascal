# mmq: Quantized mat-mat (MMQ) Pascal DP4A tiles and conversion

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/mmq/` for CUDA code, `src/pascal/mmq/` for llama code, tests under `tests/pascal/mmq/`.

## Fork-only files that move here

- `tests/pascal/mmq/wide.cu`
- `tests/pascal/mmq/opbench.cpp`

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0013 | MMQ: Pascal MoE J<=64 cap; K-quant J 80..128 rows; IQ I=128 | default-on | KEEP |
| 0032 | MMQ mid-J (56/72/80) tiles only for single-tile verify batches | default-on | KEEP |
| 0068 | MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE) | default-on | KEEP |
| 0070 | 0068 extended to IQ4_XS | default-on | MERGE INTO 0068 |
| 0118 | MMQ dst offsets 32-bit assert (revert of upstream #32374) | default-on | KEEP |
| 0210 | Alex_C.T: launches with fewer tiles than SMs are split into equal K ranges, so tiny mat-muls use the whole card (128 rows x 64 columns x 2048: about 2.4x faster); large launches and MoE launches are unchanged | default-on | NEW |
| 0211 | Alex_C.T: first IQ1_M prefill kernel and exact int8 IQ1_S tiles (8x the weight is an integer, so no src1 sums); 4-row tiles for IQ1_S, IQ2_XS and IQ2_S, with the 2-row tiles kept for the launch sizes where they measured faster on a P5000 | default-on | NEW |
| IQ4XS-WIDE | opt-in contiguous IQ4_XS wide conversion to FP32/FP16/BF16 for aligned SM61 batches (adapted from Strata, MIT) | new | NEEDS HARDWARE |
| kt-prefill | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | default-on | KEEP |
| lab-mmq-pack | GGML_CUDA_LAB_MMQ_PACK prefill matmul pairs sharing one Q8_1 pack | opt-in | REMOVE AFTER PROOF |
| pf-moe-jwide | pf-moe-jwide: widen MoE MMQ J target 1.5x on sm_61 | opt-in | REMOVE AFTER PROOF |
| q4i128 | Q4_0 MMQ I=128 on sm_61 | default-on | KEEP |
| row-innermost | Row-innermost MoE MMQ grid order (PascalForge P1) | default-on | NEEDS HARDWARE |

## Switches

Full rows in [switches.md](switches.md#mmq).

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
