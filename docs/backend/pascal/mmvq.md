# mmvq: Quantized mat-vec (MMVQ, MMVF) launch shapes, tables and vec-dot widths

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/mmvq/` for CUDA code, `src/pascal/mmvq/` for llama code, tests under `tests/pascal/mmvq/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/mmvq-autotune.h`
- `ggml/src/ggml-cuda/mmvq-moe-tune.h`
- `ggml/src/ggml-cuda/mmvq-q40-tune.h`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0008 |  | MMVQ Pascal Q8_0 nw/rpb tune header (mmvq-pascal-tune.h) | - | - | archived |
| 0009 |  | Q4_0 MMVQ nw/rpb tune (mmvq-q40-tune.h) | - | - | part of 0010 |
| 0009f | q4_0-small-matrix-warps | Q4_0 MMVQ small-K tiers (1/3/4 warps) in switch case 1 | `build: -DPASCAL_BUILD_OFF_0009f` | yes | default-on |
| 0010 | matvec-launch-table | MMVQ autotune per-type nw/rpb table (mmvq-autotune.h) | `build: -DPASCAL_BUILD_OFF_0010` | yes | default-on |
| 0011 | moe-matvec-lane-groups | MoE MMVQ lane groups for tiny K (MMVQ_MOE_LANEGROUPS) | `LLAMA_PASCAL_OFF=0011` | yes | default-on |
| 0036 | k-quant-16-byte-dot | Dense MMVQ Q4_K/Q5_K 16-byte (w16) vec_dot | `build: -DPASCAL_BUILD_OFF_0036` | yes | default-on |
| 0037 | iq4_xs-8-byte-dot | Dense MMVQ IQ4_XS 8-byte (w8) vec_dot | `build: -DPASCAL_BUILD_OFF_0037` | yes | default-on |
| 0038 | moe-q4_k-16-byte-dot | MoE MMVQ uses w16 vec_dot for Q4_K | `build: -DPASCAL_BUILD_OFF_0038` | yes | default-on |
| 0061 |  | MoE MMVQ w16 for Q5_K | - | - | part of 0038 |
| 0062 | moe-matvec-batch-limit | MoE MMVQ token cap separate from dense (MMVQ_MOE_MAX_BATCH_SIZE=16) + sm_61 per-type MoE caps | `LLAMA_PASCAL_OFF=0062` | yes | default-on |
| 0063 | matvec-batch-limit-q4_1-q2_k | Dense MMVQ ne11 cap for sm_61..6.x: Q4_1/Q2_K at 6 tokens | `LLAMA_PASCAL_OFF=0063` | yes | default-on |
| 0072 | iq4_xs-small-matrix-shape | IQ4_XS small-matrix (rows<=512 or K<=512) 4..8 token shape: 1 warp x 2 rows | `LLAMA_PASCAL_OFF=0072` | yes | default-on |
| 0080 | small-float-matvec | MMVF for Pascal small F32 matrices at 4..8 tokens | `GGML_CUDA_LP0080`, `LLAMA_PASCAL_OFF=0080` | yes | default-on |
| 0083 |  | IQ4_XS large matrix 4..8 tokens: 1 warp x 4 rows | - | - | part of 0010 |
| 0084 | iq4_xs-decode-block-once | Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21) | `build: -DLP84=0` | yes | default-on |
| 0117 | k-quant-fp32-scale-prefill | sm_61 MMQ K-quant scale multiply in fp32 (mmq_kscale_t) | `build: -DPASCAL_BUILD_OFF_0117` | yes | default-on |
| 0117b | k-quant-fp32-scale-matvec | sm_61 mat-vec K-quant scale multiply in fp32 (vmmq_kscale_t) | `build: -DGGML_CUDA_KSCALE_INT_VMMQ` | yes | default-on |
| 0145 | tiny-row-matvec | Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0; extended to Q4_K and Q6_K (1 pass, 1x4, bit-identical). | `GGML_CUDA_LP145`, `LLAMA_PASCAL_OFF=0145` | yes | default-on |
| 0145b |  | 0145: IQ4_XS max 1 pass | - | - | part of 0145 |
| 0166 | q8_0-256-wide-matvec | Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166 | `GGML_CUDA_LP166_RPB`, `LLAMA_PASCAL_OFF=0166` | yes | default-on |
| 0166b |  | down_inject launch-shape experiment (reverted) | - | - | archived |
| 0220 | low-bit-matvec | Alex_C.T: GGML_CUDA_MMVQ_LOWBIT=1: decode dot products for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S with the sign masks built in registers and the signed dot as two native DP4A; =2 also copies the type's grid table (1 to 8 KB) into shared memory per block and reads it there. Same result bits. Off by default. | `GGML_CUDA_MMVQ_LOWBIT`, `LLAMA_PASCAL_ON=0220` | yes | opt-in |
| 0226 | kd-mmvf-sm-aware-rows | Dynamic SM-wave kd-mmvf rows per block on sm_61 (F32 drops to 2 rows/block at 3..4 columns when nrows < 12*nsm so every Pascal GPU stays >=3 blocks/SM; F16 uses 4 rows/block at 1 column for <=128 rows); bit-identical. | `GGML_CUDA_KD_MMVF_R`, `LLAMA_PASCAL_OFF=0226`, `LLAMA_PASCAL_OFF=0226` | yes | default-on |
| PACKED-WARP-SUM | packed-warp-sums | packed warp sums in mul_mat_vec_q and its MoE kernel: same bits, about a third of the shuffles | `build: -DGGML_CUDA_NO_PACKED_REDUCE` | yes | new |
| kd-kt | iq4_xs-256-wide-matvec | IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8 | `GGML_CUDA_KD_KT`, `LLAMA_PASCAL_OFF=kd-kt` | yes | default-on |
| kd-mmvf | unrolled-float-matvec | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | `GGML_CUDA_KD_MMVF`, `GGML_CUDA_KD_MMVF_R`, `LLAMA_PASCAL_OFF=kd-mmvf` | yes | default-on |
| kd-moe | moe-matvec-launch-shape | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | `GGML_CUDA_KD_MOE`, `GGML_CUDA_KD_MOE_CFG`, `LLAMA_PASCAL_OFF=kd-moe` | yes | default-on |
| kt | matvec-shape-table | kt: per-shape dense MMVQ launch shapes on sm_61 (kt_table) | `GGML_CUDA_KT_MMVQ`, `LLAMA_PASCAL_OFF=kt` | yes | default-on |
| pascal-bf16-mmvf | bf16-narrow-matvec | Alex_C.T BF16 narrow matvec for sm_61 (K=256, 8192 rows, 1..4 cols) | `GGML_CUDA_PASCAL_BF16_MMVF`, `LLAMA_PASCAL_OFF=pascal-bf16-mmvf` | yes | default-on |
| pascal-iq4-moe-mmvq |  | PR #40: IQ4_XS MoE gate_up 6/7 tokens forced to MMVQ (GGML_CUDA_PASCAL_IQ4_MOE_MMVQ) | - | - | archived |
| pf-magic |  | pf-magic: magic-float I2F in Q4_K/Q5_K/Q6_K MMQ dots | - | - | build-time |
| pf-moe-rpb8 | moe-matvec-8-rows-per-block | pf-moe-rpb8: kd-moe rpb 8 via GGML_CUDA_KD_MOE_CFG; extended to 4 tokens with {4, 0, 1, 1} (expert-major grid). | `GGML_CUDA_KD_MOE_CFG` | - | part of kd-moe |
| pf-rpb | wide-matvec-rows-per-block | rows per block of dense IQ4_XS decode at 1, 2 and 3 columns; 4 when turned on, or set r1,r2,r3 | `GGML_CUDA_PF_DENSE_RPB`, `LLAMA_PASCAL_ON=pf-rpb` | yes | opt-in |
| sam-qwen4-shapes | qwen4-matvec-shapes | Sam Davila Qwen4 sm_61 launch shapes (4086d0034, 54731901c, 26ffe7ca2) | `GGML_CUDA_KT_MMVQ` | - | part of kt |
| up25479-hazard |  | Upstream #25479 adds MMVQ_PARAMETERS_PASCAL_DP4A: every fork GENERIC-gated sm_61 tuning would silently stop applying | - | - | absent |
| up32159 | moe-matvec-store-bound | Hand port of upstream #32159 (bound 1-col MUL_MAT_ID store by expert rows) | `build: -DPASCAL_BUILD_OFF_up32159` | yes | default-on |
| up32235 | float-matvec-one-write-per-warp | MMVF warp reduction: one shared-memory write per warp | `build: -DPASCAL_BUILD_OFF_up32235` | yes | default-on |
| up32239 | no-quantized-matvec-fusion | Disable quantized matvec fusion on all Pascal (cc < Volta) | - | - | in upstream |
| 0237 | keep-shared-q8-rows | Alex_C.T: sm_61 does not use upstream's Q8_1 convert scratch (#34122: a fused RMS_NORM -> MUL also writes its rows as Q8_1 for the matmuls that read it), because 0018, 0191 and the kd fusions already share those rows. Upstream's version is not timed on Pascal; LLAMA_PASCAL_OFF=0237 turns it on. | `LLAMA_PASCAL_OFF=0237` | yes | default-on |

## Switches

Full rows in [switches.md](switches.md#mmvq).

- `GGML_CUDA_KD_KT` (1): IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8
- `GGML_CUDA_KD_MMVF` (1): kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block
- `GGML_CUDA_KD_MMVF_R` (-1 (table)): kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block
- `GGML_CUDA_KD_MOE` (1): kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256
- `GGML_CUDA_KD_MOE_CFG` (unset (table: ncols 2..3 -> 4,1,1,1)): kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256
- `GGML_CUDA_KSCALE_INT_VMMQ` (undefined (build-time off-switch)): sm_61 mat-vec K-quant scale multiply in fp32 (vmmq_kscale_t)
- `GGML_CUDA_KT_MMVQ` (1): kt: per-shape dense MMVQ launch shapes on sm_61 (kt_table)
- `GGML_CUDA_LP0080` (1): MMVF for Pascal small F32 matrices at 4..8 tokens
- `GGML_CUDA_LP145` (1): Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0
- `GGML_CUDA_LP166_RPB` (-1 (use LP166_DEFAULT_RPB: ncols 1 -> 0/off, 2..3 -> 2)): Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166
- `GGML_CUDA_MMQ_MAGIC_I2F` (undefined (build-time)): pf-magic: magic-float I2F in Q4_K/Q5_K/Q6_K MMQ dots
- `GGML_CUDA_PASCAL_BF16_MMVF` (1): Alex_C.T BF16 narrow matvec for sm_61 (K=256, 8192 rows, 1..4 cols)
- `GGML_CUDA_PF_DENSE_RPB` (0,0,0): pf-rpb: dense IQ4_XS K>=2048 rows-per-block override at 1..3 cols
- `KD_KT_IQ4_ENTRIES` (build-time macro): IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8
- `KD_MMVF_TABLE` (build-time macro): kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block
- `KD_MOE_TABLE` (build-time macro): kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256
- `LP145_NW/RPB/MAXPASS` (unset (build-time; optional mmvq-lp145.h, absent)): Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0
- `LP166_DEFAULT_RPB` (build-time macro): Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166
- `LP72_NW/RPB/MMAX/KMAX` (1/2/512/512 (build-time)): IQ4_XS small-matrix (rows<=512 or K<=512) 4..8 token shape: 1 warp x 2 rows
- `LP83_NW/LP83_RPB` (1/4 (build-time; optional lp83-knobs.h, absent)): IQ4_XS large matrix 4..8 tokens: 1 warp x 4 rows
- `LP84` (1 (build-time)): Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21)
- `LP84_MAXN` (6 (build-time)): Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21)
- `MMVQ_MOE_MAX_BATCH_SIZE` (16 (build-time #ifndef)): MoE MMVQ token cap separate from dense (MMVQ_MOE_MAX_BATCH_SIZE=16) + sm_61 per-type MoE caps

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/mmvq/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.
