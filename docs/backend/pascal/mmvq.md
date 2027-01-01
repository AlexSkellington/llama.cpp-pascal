# mmvq: Quantized mat-vec (MMVQ, MMVF) launch shapes, tables and vec-dot widths

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/mmvq/` for CUDA code, `src/pascal/mmvq/` for llama code, tests under `tests/pascal/mmvq/`.

## Fork-only files that move here

- `ggml/src/ggml-cuda/mmvq-autotune.h`
- `ggml/src/ggml-cuda/mmvq-moe-tune.h`
- `ggml/src/ggml-cuda/mmvq-q40-tune.h`

## Patches

From [registry/mmvq.json](registry/mmvq.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| mmvq-dispatch | pascal-mmvq-dispatch | Pascal quantized matvec shape tables, tile launch and output-store policy. | `GGML_CUDA_PASCAL_MMVQ_DISPATCH`, `LLAMA_PASCAL_OFF=mmvq-dispatch` | yes | default-on |
| mmvq-dot | pascal-mmvq-dot | Packed quantized dot products, scale reuse and shared Q8 activation reads. | `GGML_CUDA_PASCAL_MMVQ_DOT`, `LLAMA_PASCAL_OFF=mmvq-dot` | yes | default-on |
| mmvq-experts | pascal-mmvq-experts | MoE matvec expert grouping, row blocking, scheduling and quantized layouts. | `GGML_CUDA_PASCAL_MMVQ_EXPERTS`, `LLAMA_PASCAL_OFF=mmvq-experts` | yes | default-on |
| mmvq-float | pascal-mmvq-float | Pascal floating-point matvec and shape-specific narrow kernels. | `GGML_CUDA_PASCAL_MMVQ_FLOAT`, `LLAMA_PASCAL_OFF=mmvq-float` | yes | default-on |

Historical IDs and legacy probe aliases

- `mmvq-dispatch` owns `0008`, `0009`, `0009f`, `0010`, `0063`, `0072`, `0083`, `0145`, `0145b`, `0166`, `0166b`, `kt`, `pf-rpb`, `sam-qwen4-shapes`, `up25479-hazard`
- `mmvq-dot` owns `0036`, `0037`, `0084`, `0117`, `0117b`, `0220`, `PACKED-WARP-SUM`, `kd-kt`, `pf-magic`, `up32239`, `0237`
- `mmvq-experts` owns `0011`, `0038`, `0061`, `0062`, `kd-moe`, `pascal-iq4-moe-mmvq`, `pf-moe-rpb8`, `up32159`
- `mmvq-float` owns `0080`, `0226`, `kd-mmvf`, `pascal-bf16-mmvf`, `up32235`

## Switches

See the [category switch table](registry/mmvq-switches.md).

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
- `GGML_CUDA_PASCAL_BF16_MMVF` (1): BF16 narrow matvec for sm_61 (K=256, 8192 rows, 1..4 cols)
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
