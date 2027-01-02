# mmvq switches

From [mmvq.json](mmvq.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `GGML_CUDA_KD_KT` | env | 1 | mmvq-dot | IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kt.cuh:139` | pascal | ledger |
| `GGML_CUDA_KD_MMVF` | env | 1 | mmvq-float | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | `ggml/src/ggml-cuda/pascal/mmvq/mmvf-kd.cuh:218` | pascal | ledger |
| `GGML_CUDA_KD_MMVF_R` | env | -1 (table) | mmvq-float | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | `ggml/src/ggml-cuda/pascal/mmvq/mmvf-kd.cuh:231` | pascal | ledger |
| `GGML_CUDA_KD_MOE` | env | 1 | mmvq-experts | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kd-moe.cuh:46` | pascal | ledger |
| `GGML_CUDA_KD_MOE_CFG` | env | unset (table: ncols 2..3 -> 4,1,1,1) | mmvq-experts | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kd-moe.cuh:51` | pascal | ledger |
| `GGML_CUDA_KSCALE_INT_VMMQ` | build macro | undefined (build-time off-switch) | mmvq-dot | sm_61 mat-vec K-quant scale multiply in fp32 (vmmq_kscale_t) | `ggml/src/ggml-cuda/vecdotq.cuh:455` | pascal | ledger |
| `GGML_CUDA_KT_MMVQ` | env | 1 | mmvq-dispatch | kt: per-shape dense MMVQ launch shapes on sm_61 (kt_table) | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kt.cuh:93` | pascal | ledger |
| `GGML_CUDA_LP0080` | env | 1 | mmvq-float | MMVF for Pascal small F32 matrices at 4..8 tokens | `ggml/src/ggml-cuda/mmvf.cu:1185` | pascal | ledger |
| `GGML_CUDA_LP145` | env | 1 | mmvq-dispatch | Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-lp72.cuh:54` | pascal | ledger |
| `GGML_CUDA_LP166_RPB` | env | -1 (use LP166_DEFAULT_RPB: ncols 1 -> 0/off, 2..3 -> 2) | mmvq-dispatch | Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166 | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kt.cuh:118` | pascal | ledger |
| `GGML_CUDA_MMQ_MAGIC_I2F` | build macro | undefined (build-time) | mmvq-dot | pf-magic: magic-float I2F in Q4_K/Q5_K/Q6_K MMQ dots | `ggml/src/ggml-cuda/vecdotq.cuh:472` | pascal | ledger |
| `GGML_CUDA_MMVQ_LOWBIT` | env | off (=1 dot products, =2 also grid tables in shared memory) | mmvq-dot | Alex_C.T low-bit MMVQ dot products for IQ2_XXS/XS/S and IQ3_XXS/S, same result bits | `ggml/src/ggml-cuda/mmvq.cu:56` | pascal | code |
| `GGML_CUDA_PASCAL_BF16_MMVF` | env | 1 | mmvq-float | BF16 narrow matvec for sm_61 (K=256, 8192 rows, 1..4 cols) | `ggml/src/ggml-cuda/mmvf.cu:1045` | pascal | ledger |
| `GGML_CUDA_PASCAL_MMVQ_DISPATCH` | env | unset (legacy; auto) | mmvq-dispatch | Unified Pascal MMVQ dispatch policy: off disables shape overrides, auto uses default sm_61 tables, pf-rpb enables 4-warp dense IQ4_XS rpb. | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-mode.cuh:13` | pascal | code |
| `GGML_CUDA_PASCAL_MMVQ_DOT` | env | unset (legacy; dp4a) | mmvq-dot | Unified Pascal MMVQ dot-product policy: off disables runtime overrides, dp4a uses standard DP4A + kd-kt, lowbit and lowbit-smem opt into IQ2/IQ3 low-bit dots. | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-mode.cuh:33` | pascal | code |
| `GGML_CUDA_PASCAL_MMVQ_EXPERTS` | env | unset (legacy; auto) | mmvq-experts | Unified Pascal MoE MMVQ expert launch policy: off disables runtime overrides, auto uses kd-moe/0011/0062 tables, rpb8 selects 8 rows per block. | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-mode.cuh:56` | pascal | code |
| `GGML_CUDA_PASCAL_MMVQ_FLOAT` | env | unset (legacy; fp32) | mmvq-float | Unified Pascal floating-point MMVF policy: off disables 0080/kd-mmvf/BF16-mmvf overrides, fp32 enables the sm_61 float matvec paths. | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-mode.cuh:74` | pascal | code |
| `GGML_CUDA_PF_DENSE_RPB` | env | 0,0,0 | mmvq-dispatch | pf-rpb: dense IQ4_XS K>=2048 rows-per-block override at 1..3 cols | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-kt.cuh:103` | pascal | ledger |
| `KD_KT_IQ4_ENTRIES` | build macro | build-time macro | mmvq-dot | IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8 | `ggml/src/ggml-cuda/mmvq.cu:1716` | pascal | ledger |
| `KD_MMVF_TABLE` | build macro | build-time macro | mmvq-float | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | `ggml/src/ggml-cuda/mmvf.cu:774` | pascal | ledger |
| `KD_MOE_TABLE` | build macro | build-time macro | mmvq-experts | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | `ggml/src/ggml-cuda/mmvq.cu:16` | pascal | ledger |
| `LP145_NW/RPB/MAXPASS` | build macro | unset (build-time; optional mmvq-lp145.h, absent) | mmvq-dispatch | Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0 | `ggml/src/ggml-cuda/mmvq.cu:538` | pascal | ledger |
| `LP166_DEFAULT_RPB` | build macro | build-time macro | mmvq-dispatch | Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166 | `ggml/src/ggml-cuda/mmvq.cu:1713` | pascal | ledger |
| `LP72_NW/RPB/MMAX/KMAX` | build macro | 1/2/512/512 (build-time) | mmvq-dispatch | IQ4_XS small-matrix (rows<=512 or K<=512) 4..8 token shape: 1 warp x 2 rows | `ggml/src/ggml-cuda/mmvq.cu:519` | pascal | ledger |
| `LP83_NW/LP83_RPB` | build macro | 1/4 (build-time; optional lp83-knobs.h, absent) | mmvq-dispatch | IQ4_XS large matrix 4..8 tokens: 1 warp x 4 rows | `ggml/src/ggml-cuda/mmvq.cu:8` | pascal | ledger |
| `LP84` | build macro | 1 (build-time) | mmvq-dot | Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21) | `ggml/src/ggml-cuda/mmvq.cu:841` | pascal | ledger |
| `LP84_MAXN` | build macro | 6 (build-time) | mmvq-dot | Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21) | `ggml/src/ggml-cuda/mmvq.cu:844` | pascal | ledger |
| `MMVQ_MOE_MAX_BATCH_SIZE` | build macro | 16 (build-time #ifndef) | mmvq-experts | MoE MMVQ token cap separate from dense (MMVQ_MOE_MAX_BATCH_SIZE=16) + sm_61 per-type MoE caps | `ggml/src/ggml-cuda/fusion.cu:2718` | pascal | ledger |
