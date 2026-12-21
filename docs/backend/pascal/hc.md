# hc: Hyper-connection (HC) fusions

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/hc/` for CUDA code, `src/pascal/hc/` for llama code, tests under `tests/pascal/hc/`.

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0190 | qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel | opt-in | NEEDS HARDWARE |
| 0191 | DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers | opt-in | NEEDS HARDWARE |

## Switches

Full rows in [switches.md](switches.md#hc).

- `GGML_CUDA_KD_HC` (on (=0 off)): kd: DSV4 hyper-connection kernels
- `GGML_CUDA_KTP_FUSE_HC` (on (=0 off)): kt-prefill: Q6_K hc_up MUL_MAT -> DSV4_HC_PRE runs in the MMQ write-back
- `GGML_CUDA_LP0190` (off (=1 on)): qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel
- `GGML_CUDA_LP0191` (off (=1 on)): DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/hc/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.
