# mmq: Quantized mat-mat (MMQ) Pascal DP4A tiles and conversion

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/mmq/` for CUDA code, `src/pascal/mmq/` for llama code, tests under `tests/pascal/mmq/`.

## Fork-only files that move here

- `tests/pascal/mmq/wide.cu`
- `tests/pascal/mmq/opbench.cpp`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0013 | moe-tile-width-cap | MMQ: Pascal MoE J<=64 cap; K-quant J 80..128 rows; IQ I=128 | `LLAMA_PASCAL_OFF=0013` | yes | default-on |
| 0032 | mid-width-tiles-for-single-tile-batches | MMQ mid-J (56/72/80) tiles only for single-tile verify batches | `LLAMA_PASCAL_OFF=0032` | yes | default-on |
| 0068 | moe-tiles-with-128-threads | MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE) | `GGML_CUDA_LP0068`, `LLAMA_PASCAL_OFF=0068` | yes | default-on |
| 0070 |  | 0068 extended to IQ4_XS | - | - | part of 0068 |
| 0118 | dst-offset-32bit-assert | MMQ dst offsets 32-bit assert (revert of upstream #32374) | none, a safety check: without it a very large output would write to wrong addresses | yes | default-on |
| 0210 | split-small-launches | Alex_C.T: launches with fewer tiles than SMs are split into equal K ranges, so tiny mat-muls use the whole card (128 rows x 64 columns x 2048: about 2.4x faster); large launches and MoE launches are unchanged | `GGML_CUDA_ALEX_C_T_SPLIT`, `LLAMA_PASCAL_OFF=0210` | yes | default-on |
| 0211 | iq1m-prefill-kernel | First prefill kernel for IQ1_M (off: the decode kernel runs column by column) and exact int8 tiles for IQ1_S: 8 times the weight is an integer, so no sums over the activations are needed. The switch covers IQ1_M. | `LLAMA_PASCAL_OFF=0211` | yes | default-on |
| 0211-rows | four-row-low-bit-tiles | Tiles with 128 rows for IQ1_S, IQ2_XS and IQ2_S. When it fires, the launch keeps the 64-row tiles because they measured faster at that size on a P5000. | `LLAMA_PASCAL_OFF=0211-rows` | yes | default-on |
| 0212 | scaled-q3_k-tile | Q3_K prefill kernel that multiplies the 6 bit scale into the int8 weight while loading and then runs the Q8_0 kernel. Same result bits. Fires at the sizes where it measured faster on a P5000. | `LLAMA_PASCAL_OFF=0212` | yes | default-on |
| 0214 | tile-width-by-load | Picks the tile width of a dense prefill launch by the number of tiles on the busiest core group (SM), which works on two tiles at a time. Also compares with a launch that 0210 splits. Same result bits unless a width starts, stops or changes such a split (rounding only). Used for IQ4_XS, IQ4_NL, Q8_0, Q4_0 and the Q2_K to Q6_K formats, where it was measured. Fires when another width than the widest one is chosen. | `LLAMA_PASCAL_OFF=0214` | yes | default-on |
| 0216 | integer-q2_k-prefill | Q2_K batch kernel in integers: the sub-block scale is multiplied into the int8 weight and the minimums are summed with DP2A, so there are two conversions to float per 64 weights. Its tile loader starts all reads before the first store. 1 to 62 % faster on a P5000 (108 sizes). Rounding differs from the older kernel. | `build: -DPASCAL_BUILD_OFF_0216` | yes | default-on |
| 0221 | dp2a-w8a16-prefill | Alex_C.T: GGML_CUDA_DP2A_PREFILL=1: Q8_0 weights times int16 activations (one float scale per 32) with DP2A for prefill batches of 64 columns and more (a larger value is the smallest batch). The stage of a weight row is read as 8-byte words and the next stage's weights are fetched into registers while the current one is computed (GGML_CUDA_DP2A_PREFILL_PREFETCH=0 turns that off). An accuracy option (int16 activations), not a speed one. Off by default. | `GGML_CUDA_DP2A_PREFILL`, `GGML_CUDA_DP2A_PREFILL_PREFETCH`, `LLAMA_PASCAL_ON=0221` | yes | opt-in |
| 0227 | mmq-tile-width-j72-tail-wave | Allow 0214 tile-width selection to pick J=72 for Q8_0 when it eliminates a tail wave by >=25% in the SM-wave cost model (dynamic from device nsm). | `LLAMA_PASCAL_OFF=0227`, `LLAMA_PASCAL_OFF=0227` | yes | default-on |
| 0228 | compact-iq1m-iq2-dp4a-prefill | Compact-scale DP4A prefill kernels for IQ1_M, IQ2_XS, and IQ2_S on SM 6.1: IQ1_M packs 16 odd sub-block scales into 8 planar uint16_t pairs and combines each 16-weight DP4A pair with single-cycle DP2A (zero spills, rel_diff 1e-7); IQ2_XS and IQ2_S pack 16 scales into 8 planar half2s (32 B/row vs 64 B/row, rel_diff 2e-4). Unlocks I=128 at J=64..80 in 48 KB SMEM, uses load-all-first tile loaders, and enables 0214 wave-aware tile width selection. +6.5 to +28% on 30-SM GP102 and +9 to +40% on 20-SM GP104 across prefill batches 128-2048. | `build: -DPASCAL_BUILD_OFF_0228` | yes | default-on |
| 0229 | q5-dp4a-prefill-tile-tuning | Q5_0 and Q5_1 DP4A prefill tile tuning and branchless Q5_0 5th-bit sign-extension on SM 6.1: unlocks I=128 for J=24..80 (fallback=false) and I=64 for J=8..64 (fallback=true), adds Q5_0/Q5_1 to Alex_C_T_small_tiles (J=64) and 0214 wave-aware tile width selection, and replaces Q5_0's 16 shift/mask/or + vsub4 ops with branchless __vcmpeq4 (-72 SASS ops/tile, 0 spills, rel_diff 0.0). Wins up to +73% on 30-SM GP102 and +91.5% on 20-SM GP104 across fallback and prefill batches. | `build: -DPASCAL_BUILD_OFF_0229` | yes | default-on |
| IQ4XS-WIDE | iq4_xs-wide-conversion | opt-in contiguous IQ4_XS wide conversion to FP32/FP16/BF16 for aligned SM61 batches (adapted from Strata, MIT) | `GGML_CUDA_PASCAL_IQ4_WIDE`, `LLAMA_PASCAL_OFF=IQ4XS-WIDE` | yes | new |
| kt-prefill | qwen4-prefill-tiles | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `GGML_CUDA_KTP_MMQ_Q5`, `GGML_CUDA_KTP_MMQ_Q6`, `GGML_CUDA_KTP_MMQ_Q8`, `GGML_CUDA_KTP_QUANT`, `LLAMA_PASCAL_OFF=kt-prefill` | yes | default-on |
| lab-mmq-pack | shared-prefill-activation | neighbouring prefill multiplications with the same input share one packed copy of it | `GGML_CUDA_LAB_MMQ_PACK`, `GGML_CUDA_LAB_MMQ_PACK_TRACE`, `LLAMA_PASCAL_ON=lab-mmq-pack` | yes | opt-in |
| pf-moe-jwide | wide-moe-tiles | pf-moe-jwide: widen MoE MMQ J target 1.5x on sm_61 | `GGML_CUDA_PF_MOE_JWIDE`, `LLAMA_PASCAL_ON=pf-moe-jwide` | yes | opt-in |
| q4i128 | q4_0-128-row-tiles | Q4_0 prefill kernel works on 128 rows per tile instead of 64 on Pascal (SM 6.1) | `build: -DPASCAL_BUILD_OFF_q4i128` | yes | default-on |
| row-innermost | moe-row-first-order | Row-innermost MoE MMQ grid order (PascalForge P1) | `GGML_CUDA_MMQ_ROW_INNERMOST`, `LLAMA_PASCAL_OFF=row-innermost` | yes | default-on |
| 0232 | dp2a-w4a16-prefill | Alex_C.T: W4A16 DP2A prefill matmul (Q4_0, Q4_K, IQ4_XS weights x int16 activations, 0 spills, occupancy 2 on sm_61) plus activation-aware native F16 (A16) -> DP2A dispatch. Native F16 src1 routes directly to DP2A for N >= 16 instead of falling back to cuBLAS dequant+SGEMM or down-quantizing to A8. For F32 src1, opt-in via GGML_CUDA_DP2A_W4A16=1 (or =N for min batch, or inherits GGML_CUDA_DP2A_PREFILL); GGML_CUDA_DP2A_W4A16=0 disables both W4A16 and native F16 DP2A. | `GGML_CUDA_DP2A_W4A16`, `LLAMA_PASCAL_OFF=0232` | yes | on (native F16 A16) / opt-in (F32 src1) |
| 0233 | ffma-pascal | Alex_C.T: Pascal Tier-3 FP32/FFMA matmul acceleration for F16, BF16, and F32 weights on sm_61. (1) Generalizes multi-row kd-mmvf to K % 512 == 0 (K >= 512) and N = 1..8 (covering 4-chat/spec-verify routers and non-2048 shapes, bit-identical reduction). (2) Adds zero-spill fused F16/BF16 -> F32 FFMA kernels (warp-streaming for N=9..48 or M<=512 N<=64, 64x32 for N=49..96, 128x64 for N=97..160) eliminating the VRAM dequant pass before cublasSgemm, plus skinny-M F32 warp-streaming (M<=512, N=9..48). Large dense N > 160 stays on cuBLAS SGEMM. GGML_CUDA_FFMA_PASCAL=0 disables. | `GGML_CUDA_FFMA_PASCAL`, `LLAMA_PASCAL_OFF=0233` | yes | on |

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
