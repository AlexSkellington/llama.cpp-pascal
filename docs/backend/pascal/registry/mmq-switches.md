# mmq switches

From [mmq.json](mmq.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_ALEX_C_T_SPLIT` | env | 1 | mmq-tiles | Split MUL_MAT launches with fewer tiles than SMs into equal K ranges on Pascal (Alex_C.T) | `ggml/src/ggml-cuda/mmq.cu:32` | pascal | code |
| `GGML_CUDA_DP2A_PREFILL` | env | off (=1 batches of 64+, N = smallest batch) | mmq-arithmetic | Alex_C.T DP2A prefill matmul: Q8_0 weights x int16 activations (W8A16) | `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-dp2a.cu:442` | pascal | code |
| `GGML_CUDA_DP2A_PREFILL_PREFETCH` | env | 1 (=0 off) | mmq-arithmetic | register prefetch of the next weight stage in the Alex_C.T DP2A prefill matmul (0221) | `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-dp2a.cu:434` | pascal | code |
| `GGML_CUDA_DP2A_W4A16` | env | auto (on for native F16 src1 N>=16; follows GGML_CUDA_DP2A_PREFILL for F32 src1; =0 off, =1 N>=64, =N min batch) | mmq-arithmetic | Alex_C.T DP2A W4A16 prefill matmul (Q4_0/Q4_K/IQ4_XS x int16) and native F16 A16 activation routing (0232) | `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-dp2a.cu:459` | pascal | code |
| `GGML_CUDA_FFMA_PASCAL` | env | 1 (=0 off) | mmq-arithmetic | Pascal Tier-3 FP32/FFMA fused matmul (generalized kd-mmvf N=1..8/K%512==0 + zero-dequant F16/BF16/F32 FFMA N=9..160) (0233) | `ggml/src/ggml-cuda/pascal/mmq/alex-c-t-ffma.cu:417`<br>`ggml/src/ggml-cuda/pascal/mmvq/mmvf-kd.cuh:187` | pascal | code |
| `GGML_CUDA_KTP_MMQ_Q5` | env | 1 | mmq-tiles | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/mmq.cu:561` | pascal | ledger |
| `GGML_CUDA_KTP_MMQ_Q6` | env | 1 | mmq-tiles | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/mmq.cu:562` | pascal | ledger |
| `GGML_CUDA_KTP_MMQ_Q8` | env | 1 | mmq-tiles | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/mmq.cu:560` | pascal | ledger |
| `GGML_CUDA_KTP_MOE_PAIR` | env | on (=0 off) | mmq-tiles | kt-prefill: pair adjacent MUL_MAT_ID launches on sm_61 | `ggml/src/ggml-cuda/pascal/mmq/ggml-cuda-moe-pair.cuh:25` | pascal | code (read by eye) |
| `GGML_CUDA_KTP_QUANT` | env | 1 | mmq-tiles | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/quantize.cu:875` | pascal | ledger |
| `GGML_CUDA_LAB_MMQ_PACK` | env | 0 | mmq-arithmetic | GGML_CUDA_LAB_MMQ_PACK prefill matmul pairs sharing one Q8_1 pack | `ggml/src/ggml-cuda/ggml-cuda.cu:3022` | pascal | ledger |
| `GGML_CUDA_LP0068` | env | 1 | mmq-tiles | MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE) | `ggml/src/ggml-cuda/mmq.cu:544` | pascal | ledger |
| `GGML_CUDA_MMQ_ROW_INNERMOST` | env | 1 | mmq-tiles | Row-innermost MoE MMQ grid order (PascalForge P1) | `ggml/src/ggml-cuda/mmq.cu:23` | pascal | ledger |
| `GGML_CUDA_PASCAL_IQ4_WIDE` | env | off (=1 on) | mmq-lowbit | opt-in: wider IQ4_XS to F16/F32 dequantization on sm_61 (Strata-derived, MIT notice kept) | `ggml/src/ggml-cuda/convert.cu:450` | #70 | code (read by eye) |
| `GGML_CUDA_PASCAL_L2_TUNING` | env | off | mmq-tiles | Opt into Pascal L2/SM-aware MMQ traversal, attention split limits, and streaming loads for aligned linear IQ4_NL indexer scans. | `ggml/src/ggml-cuda/pascal/diag/pascal-l2-tuning.cuh:13` | pascal | code |
| `GGML_CUDA_PASCAL_MMQ_ARITHMETIC` | env | unset (legacy; fp32) | mmq-arithmetic | Unified Pascal MMQ arithmetic policy: off disables FFMA/DP2A/pack, fp32 runs Tier-3 FFMA + native F16 DP2A, dp2a/dp2a-w4a16/dp2a-w8a16 enable INT16xINT8 prefill, pack enables shared Q8_1 packing. | `ggml/src/ggml-cuda/pascal/mmq/mmq-mode.cuh:53` | pascal | code |
| `GGML_CUDA_PASCAL_MMQ_LOWBIT` | env | unset (legacy; dp4a) | mmq-lowbit | Unified Pascal low-bit MMQ policy: off disables 0211/0212/wide overrides, dp4a uses DP4A low-bit MMQ, wide also opts into wide IQ4_XS dequantization. | `ggml/src/ggml-cuda/pascal/mmq/mmq-mode.cuh:33` | pascal | code |
| `GGML_CUDA_PASCAL_MMQ_TILES` | env | unset (legacy; auto) | mmq-tiles | Unified Pascal MMQ tile and grid policy: off disables tile/split/pair overrides, auto uses default sm_61 tiles, jwide widens MoE J target 1.5x. | `ggml/src/ggml-cuda/pascal/mmq/mmq-mode.cuh:13` | pascal | code |
| `GGML_CUDA_PF_MOE_JWIDE` | env | 0 | mmq-tiles | pf-moe-jwide: widen MoE MMQ J target 1.5x on sm_61 | `ggml/src/ggml-cuda/mmq.cu:603` | pascal | ledger |
| `KTP_QUANT_NT` | build macro | 4 (build-time) | mmq-tiles | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | `ggml/src/ggml-cuda/quantize.cu:787` | pascal | ledger |
| `LP70_IQ4_JMAX` | build macro | 32 (build-time) | mmq-tiles | 0068 extended to IQ4_XS | `ggml/src/ggml-cuda/mmq.cuh:224` | pascal | ledger |
| `LP70_IQ4_NT/OCC/I/JMAX` | build macro | 128/3/64/32 (build-time) | mmq-tiles | MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE) | `ggml/src/ggml-cuda/mmq.cuh:215` | pascal | ledger |
