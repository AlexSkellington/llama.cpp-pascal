# mmvq: Quantized mat-vec (MMVQ, MMVF) launch shapes, tables and vec-dot widths

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/mmvq/` for CUDA code, `src/pascal/mmvq/` for llama code, tests under `tests/pascal/mmvq/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/mmvq-autotune.h`
- `ggml/src/ggml-cuda/mmvq-moe-tune.h`
- `ggml/src/ggml-cuda/mmvq-q40-tune.h`

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0008 | MMVQ Pascal Q8_0 nw/rpb tune header (mmvq-pascal-tune.h) | dead | ARCHIVE |
| 0009 | Q4_0 MMVQ nw/rpb tune (mmvq-q40-tune.h) | default-on | MERGE INTO 0010 |
| 0009f | Q4_0 MMVQ small-K tiers (1/3/4 warps) in switch case 1 | default-on | REWORK |
| 0010 | MMVQ autotune per-type nw/rpb table (mmvq-autotune.h) | default-on | REWORK |
| 0011 | MoE MMVQ lane groups for tiny K (MMVQ_MOE_LANEGROUPS) | default-on | KEEP |
| 0036 | Dense MMVQ Q4_K/Q5_K 16-byte (w16) vec_dot | default-on | KEEP |
| 0037 | Dense MMVQ IQ4_XS 8-byte (w8) vec_dot | default-on | KEEP |
| 0038 | MoE MMVQ uses w16 vec_dot for Q4_K | default-on | KEEP |
| 0061 | MoE MMVQ w16 for Q5_K | default-on | MERGE INTO 0038 |
| 0062 | MoE MMVQ token cap separate from dense (MMVQ_MOE_MAX_BATCH_SIZE=16) + sm_61 per-type MoE caps | default-on | KEEP |
| 0063 | Dense MMVQ ne11 cap for sm_61..6.x: Q4_1/Q2_K at 6 tokens | default-on | KEEP |
| 0072 | IQ4_XS small-matrix (rows<=512 or K<=512) 4..8 token shape: 1 warp x 2 rows | default-on | REWORK |
| 0080 | MMVF for Pascal small F32 matrices at 4..8 tokens | default-on | KEEP |
| 0083 | IQ4_XS large matrix 4..8 tokens: 1 warp x 4 rows | default-on | MERGE INTO 0010 |
| 0084 | Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21) | default-on | KEEP |
| 0117 | sm_61 MMQ K-quant scale multiply in fp32 (mmq_kscale_t) | default-on | KEEP |
| 0117b | sm_61 mat-vec K-quant scale multiply in fp32 (vmmq_kscale_t) | default-on | KEEP |
| 0145 | Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0 | default-on | KEEP |
| 0145b | 0145: IQ4_XS max 1 pass | default-on | MERGE INTO 0145 |
| 0166 | Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166 | default-on | REWORK |
| 0166b | down_inject launch-shape experiment (reverted) | reverted | ARCHIVE |
| PACKED-WARP-SUM | packed warp sums in mul_mat_vec_q and its MoE kernel: same bits, about a third of the shuffles | new | NEEDS HARDWARE |
| kd-kt | IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8 | default-on | KEEP |
| kd-mmvf | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | default-on | KEEP |
| kd-moe | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | default-on | REWORK |
| kt | kt: per-shape dense MMVQ launch shapes on sm_61 (kt_table) | default-on | REWORK |
| pascal-bf16-mmvf | Alex_C.T BF16 narrow matvec for sm_61 (K=256, 8192 rows, 1..4 cols) | default-on | KEEP |
| pascal-iq4-moe-mmvq | PR #40: IQ4_XS MoE gate_up 6/7 tokens forced to MMVQ (GGML_CUDA_PASCAL_IQ4_MOE_MMVQ) | dead | ARCHIVE |
| pf-magic | pf-magic: magic-float I2F in Q4_K/Q5_K/Q6_K MMQ dots | build-time | NEEDS HARDWARE |
| pf-moe-rpb8 | pf-moe-rpb8: kd-moe rpb 8 via GGML_CUDA_KD_MOE_CFG | opt-in | NEEDS HARDWARE |
| pf-rpb | pf-rpb: dense IQ4_XS K>=2048 rows-per-block override at 1..3 cols | opt-in | REMOVE AFTER PROOF |
| sam-qwen4-shapes | Sam Davila Qwen4 sm_61 launch shapes (4086d0034, 54731901c, 26ffe7ca2) | default-on | KEEP |
| up25479-hazard | Upstream #25479 adds MMVQ_PARAMETERS_PASCAL_DP4A: every fork GENERIC-gated sm_61 tuning would silently stop applying | absent | REWORK |
| up32159 | Hand port of upstream #32159 (bound 1-col MUL_MAT_ID store by expert rows) | default-on | UPSTREAM REPLACED |
| up32235 | MMVF warp reduction: one shared-memory write per warp | default-on | KEEP |
| up32239 | Disable quantized matvec fusion on all Pascal (cc < Volta) | default-on | UPSTREAM REPLACED |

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
