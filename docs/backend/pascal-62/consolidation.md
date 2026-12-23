# Patch consolidation by category (Claude + Codex, issue 62)

Base: `80516adfd` (origin/pascal). Upstream merge base: `115deee8e`. Branch: `audit/pascal-62-sm61`. Machine-readable copy: [consolidation.json](consolidation.json). Codex's per-number evidence index stays in [ledger.md](ledger.md); this file groups the same patches by category with a keep / merge / drop disposition for each.

## Collaboration

This branch is joint work. Codex (16 commits ending at `e3824d1cc`) built the hardware-qualified base: the shared-pool speculative reservation fix, the bounded-window MTP fit probe, the adaptive ubatch retry, one Pascal attention shape policy, two opt-in SM61 kernels (IQ4_NL pack pair, IQ4_XS wide conversion), the PLE mapping work, the per-number ledger and the measurements on two P5000s. Claude (13 commits on top, plus the docs commit, then 3 more: the dispatch trace and in-place PLE registration, the ubatch speed table, and packed warp sums) ported its separate consolidation branch onto Codex's: the dead-code and duplicate-reader cleanups, two crash fixes, staged-V eval cases, the opt-in wide staged-V gate (moved into Codex's policy header), the P6000 mixed-pair split, two opt-in fusions with test-backend-ops cases, a GCC 13 build fix, cheaper table lookups inside Codex's two Strata-derived kernels (same output, still opt-in, MIT notice kept), and this category ledger. Where both fixed the same thing (MTP window resolution, the 0190 launch counter link error, the mmvq warnings), Codex's version was kept and Claude's dropped. Conflicts were resolved toward Codex's code. Nothing in Claude's commits has run on a GPU yet.

## Counts

| measure | before (pascal) | after this branch | if every disposition below is applied |
|---|---|---|---|
| active families (labels with a live entry) | 86 | 86 | 83 |
| live ledger entries | 236 | 248 | 180 |

The commits on this branch remove only dead or duplicate code or add opt-ins, so the family count does not move. New entries sit in existing families. The last column counts what stays (KEEP, REWORK, NEEDS HARDWARE) once the MERGE, ARCHIVE, REMOVE AFTER PROOF and UPSTREAM REPLACED items are carried out. Dispositions over all 330 entries:

- KEEP: 134
- ARCHIVE: 80
- MERGE: 58
- NEEDS HARDWARE: 32
- REWORK: 16
- REMOVE AFTER PROOF: 5
- UPSTREAM REPLACED: 5

## Commits by Codex

| commit | change | ledger ids |
|---|---|---|
| `0841325b4` | shared Pascal decode and staged prefill shape checks, dead launcher gates dropped | 0031, 0162, PR#32, PR#37, PASCAL-POLICY |
| `c8b5aea5c` | MTP window resolved the same way for allocation and trimming | MTP-KV-WINDOW, MTP-CTX-FIT |
| `8affee597` | opt-in fused IQ4_NL DP4A tile preparation (GGML_CUDA_PASCAL_PACK_PAIR) | IQ4NL-PACK-PAIR |
| `0f8af7789` | adaptive ubatch table retried once after fit settles | 0175 |
| `d0802a79d` | shared KV reserved against the active draft depth | KV-POOL-SCHED, KV-POOL-SPEC-RESERVE |
| `abca4e011` | portable mapped PLE weights under tensor split, real GET_ROWS placement reported | PLE-UVA, PLE-TENSOR-GATHER |
| `3b16efe94` | opt-in IQ4_XS wide conversion adapted from Strata (GGML_CUDA_PASCAL_IQ4_WIDE) | IQ4XS-WIDE |
| `fa6b90349` | pooled MTP fit probe sized with the bounded window | 0112, MTP-CTX-FIT, KV-POOL-SCHED |
| `a8796731c` | tests: mapped Q8_0 row gathers vs CPU | PLE-TENSOR-GATHER |
| `7ba729c7a` | tests: paired CUDA comparisons for packing and conversion | IQ4NL-PACK-PAIR, IQ4XS-WIDE |
| `6b41bbb52` | PLE: CPU gather kept, GPU reads behind GGML_CUDA_PLE_TENSOR_GATHER | PLE-UVA, PLE-TENSOR-GATHER |
| `b423d0a84` | launch counter resolved from the active device, MMVQ warnings fixed | 0190, 0145 |

## Commits by Claude

| commit | change | ledger ids |
|---|---|---|
| `7f986f9bd` | cleanup: unreachable sm_61 MMVQ tuning branches removed | 0008, 0010, 0011, 0072, pascal-iq4-moe-mmvq |
| `84ac8f22f` | cleanup: DP4A route helpers merged (K8T/V8T launch, trace reader, 0123 q8_0 branches); the 0031 gate part was already done by 0841325b4 | 0027, 0050, 0067, 0073, 0111, 0123, 0172, 0186, fa-trace-flags |
| `1fd816f98` | cleanup: one reader per kill switch (kd_env_on), stale comments | 0018, 0023, 0025, 0049, 0077b, 0081, 0122, 0144, 0146, 0152, 0158, 0169b, 0190, GGML_CUDA_POOL_LOG, kd-fuse (fusion part) |
| `d8bd7805f` | cleanup: host switches parsed once (0085 mode, 0137 level, UB_KV log, 0140 debug) | 0085, 0137, 0140, 0164, 0175, 0176, 0185 |
| `d01ab4b2a` | comment only: pf-rpb notes | pf-rpb, pf-moe-rpb8 |
| `560c2da5d` | fix: GGML_CUDA_LP0071=0 with q8_0 K + q4_0 V no longer aborts | 0071, 0111 |
| `f96062930` | fix: DP4A prefill pre-pass refuses shapes whose head stride overflows int32 | 0027, 0111 |
| `002367861` | tests: staged-V prefill eval cases | PR#32, PR#35, PR#37 |
| `fbea50c53` | opt-in GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE, as a wide flag on pascal_attention::staged_shape | PR#35, GGML_CUDA_PASCAL_DUAL_KV_STAGING, GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL |
| `7ad9043a4` | P6000: -sm tensor splits by total memory on a mixed pair (equal pairs unchanged) | P6000-SPLIT |
| `3cd839df6` | opt-in fusions GGML_CUDA_FUSE_STRIDED_GATE and GGML_CUDA_FUSE_VIEW_SUM, with test-backend-ops cases | FUSE-STRIDED-GATE, FUSE-VIEW-SUM |
| `f4ad30574` | build fix: GCC 13 false -Wstringop-overflow in common/chat.cpp (fails the CUDA CI job, already on pascal) | (build fix in common/chat.cpp, not a numbered patch) |
| `a49604330` | Strata-derived opt-ins kept and improved: cheaper IQ4 lookups in GGML_CUDA_PASCAL_IQ4_WIDE and GGML_CUDA_PASCAL_PACK_PAIR, bit-identical | IQ4NL-PACK-PAIR, IQ4XS-WIDE |
| `2039e2dc2` | dispatch trace (GGML_CUDA_DISPATCH_TRACE, dispatch_diff.py, DT-UNPACK notes); PLE table registered in place from the file mapping, no pinned copy | DISPATCH-TRACE, PLE-UVA |
| `921f97079` | LLAMA_UB_SPEED_TABLE: fastest ubatch per context length from a per-GPU-set table (ub_calibrate.py) | UB-SPEED-TABLE, 0175 |
| `e2522d468` | packed warp sums in mul_mat_vec_q (default, same bits) and, as a build opt-in, in FA vec | PACKED-WARP-SUM, FATTN-VEC-PACKED-KQ |

Codex's docs and replay-script commits (`4ba950363`, `158d1326c`, `d45508767`, `e3824d1cc`) change no runtime code. Every code commit is a rollback point.

## Categories

### Matrix multiply (MMVQ, MMQ, conversion)

48 entries in 11 families. KEEP 22, REWORK 7, NEEDS HARDWARE 6, MERGE 5, ARCHIVE 3, REMOVE AFTER PROOF 3, UPSTREAM REPLACED 2.

#### kscale

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0117 | sm_61 MMQ K-quant scale multiply in fp32 (mmq_kscale_t) | default-on | KEEP | claude |  |
| 0117b | sm_61 mat-vec K-quant scale multiply in fp32 (vmmq_kscale_t) | default-on | KEEP | claude |  |
| pf-magic | pf-magic: magic-float I2F in Q4_K/Q5_K/Q6_K MMQ dots | build-time | NEEDS HARDWARE | claude |  |

#### lp0018-group

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0192 | Record-then-merge paired launches for lp0018 groups (MMVQ part) | opt-in | NEEDS HARDWARE | claude |  |

#### mmq-ktp

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| kt-prefill | kt-prefill: Qwen4 dense MMQ tile overrides + batched quantize | default-on | KEEP | claude |  |

#### mmq-lab

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| lab-mmq-pack | GGML_CUDA_LAB_MMQ_PACK prefill matmul pairs sharing one Q8_1 pack | opt-in | REMOVE AFTER PROOF | claude |  |

#### mmq-pascal-tiles

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0013 | MMQ: Pascal MoE J<=64 cap; K-quant J 80..128 rows; IQ I=128 | default-on | KEEP | claude |  |
| 0032 | MMQ mid-J (56/72/80) tiles only for single-tile verify batches | default-on | KEEP | claude |  |
| 0068 | MoE K-quant MMQ 128-thread launch bounds (GGML_PREC_Q8_LPMOE) | default-on | KEEP | claude |  |
| 0070 | 0068 extended to IQ4_XS | default-on | MERGE INTO 0068 | claude |  |
| 0118 | MMQ dst offsets 32-bit assert (revert of upstream #32374) | default-on | KEEP | claude |  |
| IQ4XS-WIDE | opt-in contiguous IQ4_XS wide conversion to FP32/FP16/BF16 for aligned SM61 batches (adapt | new | NEEDS HARDWARE | both | 3b16efe94 (Codex), 7ba729c7a (Codex), a49604330 (Claude) |
| pf-moe-jwide | pf-moe-jwide: widen MoE MMQ J target 1.5x on sm_61 | opt-in | REMOVE AFTER PROOF | claude |  |
| q4i128 | Q4_0 MMQ I=128 on sm_61 | default-on | KEEP | claude |  |
| row-innermost | Row-innermost MoE MMQ grid order (PascalForge P1) | default-on | NEEDS HARDWARE | claude |  |

#### mmvf

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0080 | MMVF for Pascal small F32 matrices at 4..8 tokens | default-on | KEEP | claude |  |
| kd-mmvf | kd-mmvf: unrolled K=2048 F32/F16/BF16 matvec with R rows per block | default-on | KEEP | claude |  |
| pascal-bf16-mmvf | Codex BF16 narrow matvec for sm_61 (K=256, 8192 rows, 1..4 cols) | default-on | KEEP | claude |  |
| up32235 | MMVF warp reduction: one shared-memory write per warp | default-on | KEEP | claude |  |

#### mmvq-dispatch

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0062 | MoE MMVQ token cap separate from dense (MMVQ_MOE_MAX_BATCH_SIZE=16) + sm_61 per-type MoE c | default-on | KEEP | claude |  |
| 0063 | Dense MMVQ ne11 cap for sm_61..6.x: Q4_1/Q2_K at 6 tokens | default-on | KEEP | claude |  |
| PACKED-WARP-SUM | packed warp sums in mul_mat_vec_q and its MoE kernel: same bits, about a third of the shuf | new | NEEDS HARDWARE | claude | e2522d468 (Claude) |
| pascal-iq4-moe-mmvq | PR #40: IQ4_XS MoE gate_up 6/7 tokens forced to MMVQ (GGML_CUDA_PASCAL_IQ4_MOE_MMVQ) | dead | ARCHIVE | claude | 7f986f9bd (Claude) |
| up32159 | Hand port of upstream #32159 (bound 1-col MUL_MAT_ID store by expert rows) | default-on | UPSTREAM REPLACED | claude |  |
| up32239 | Disable quantized matvec fusion on all Pascal (cc < Volta) | default-on | UPSTREAM REPLACED | claude |  |

#### mmvq-kt

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| kd-kt | IQ4_XS K=256 dense: 1 warp, 4 lane groups of 8 | default-on | KEEP | claude |  |
| kt | kt: per-shape dense MMVQ launch shapes on sm_61 (kt_table) | default-on | REWORK | claude |  |
| pf-rpb | pf-rpb: dense IQ4_XS K>=2048 rows-per-block override at 1..3 cols | opt-in | REMOVE AFTER PROOF | claude | d01ab4b2a (Claude) |
| sam-qwen4-shapes | Sam Davila Qwen4 sm_61 launch shapes (4086d0034, 54731901c, 26ffe7ca2) | default-on | KEEP | claude |  |

#### mmvq-launch-shape-tables

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0008 | MMVQ Pascal Q8_0 nw/rpb tune header (mmvq-pascal-tune.h) | dead | ARCHIVE | claude | 7f986f9bd (Claude) |
| 0009 | Q4_0 MMVQ nw/rpb tune (mmvq-q40-tune.h) | default-on | MERGE INTO 0010 | claude |  |
| 0009f | Q4_0 MMVQ small-K tiers (1/3/4 warps) in switch case 1 | default-on | REWORK | claude |  |
| 0010 | MMVQ autotune per-type nw/rpb table (mmvq-autotune.h) | default-on | REWORK | claude | 7f986f9bd (Claude) |
| 0072 | IQ4_XS small-matrix (rows<=512 or K<=512) 4..8 token shape: 1 warp x 2 rows | default-on | REWORK | claude | 7f986f9bd (Claude) |
| 0083 | IQ4_XS large matrix 4..8 tokens: 1 warp x 4 rows | default-on | MERGE INTO 0010 | claude |  |
| 0145 | Tiny-K single-column MMVQ tier for IQ4_NL/IQ4_XS/Q8_0 | default-on | KEEP | both | b423d0a84 (Codex) |
| 0145b | 0145: IQ4_XS max 1 pass | default-on | MERGE INTO 0145 | claude |  |
| 0166 | Q8_0 K=256 (8 blocks) dense 1..3 col: 1 warp, rpb from LP166 | default-on | REWORK | claude |  |
| 0166b | down_inject launch-shape experiment (reverted) | reverted | ARCHIVE | claude |  |
| up25479-hazard | Upstream #25479 adds MMVQ_PARAMETERS_PASCAL_DP4A: every fork GENERIC-gated sm_61 tuning wo | absent | REWORK | claude |  |

#### mmvq-moe

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0011 | MoE MMVQ lane groups for tiny K (MMVQ_MOE_LANEGROUPS) | default-on | KEEP | claude | 7f986f9bd (Claude) |
| kd-moe | kd-moe MoE launch shape (rpb/swap/w8/minb) for IQ4_XS K=2048 and Q4_K K=256 | default-on | REWORK | claude |  |
| pf-moe-rpb8 | pf-moe-rpb8: kd-moe rpb 8 via GGML_CUDA_KD_MOE_CFG | opt-in | NEEDS HARDWARE | claude | d01ab4b2a (Claude) |

#### mmvq-vecdot-width

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0036 | Dense MMVQ Q4_K/Q5_K 16-byte (w16) vec_dot | default-on | KEEP | claude |  |
| 0037 | Dense MMVQ IQ4_XS 8-byte (w8) vec_dot | default-on | KEEP | claude |  |
| 0038 | MoE MMVQ uses w16 vec_dot for Q4_K | default-on | KEEP | claude |  |
| 0061 | MoE MMVQ w16 for Q5_K | default-on | MERGE INTO 0038 | claude |  |
| 0084 | Dense IQ4_XS MMVQ: decode each weight block once for 2..6 tokens (PR #21) | default-on | KEEP | claude |  |

### Attention (DP4A flash attention, staged prefill, allocator)

44 entries in 13 families. KEEP 21, MERGE 12, REWORK 6, NEEDS HARDWARE 4, ARCHIVE 1.

#### diagnostics

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| fa-trace-flags | GGML_CUDA_LP0027_TRACE / GGML_CUDA_LP0024_TRACE route tracing | diagnostic-only | REWORK | claude | 84ac8f22f (Claude) |

#### dp4a-fa-common

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0071 | q8_0 K + q4_0 V on every lab q8 route (q4 V loader, V8T q4 decode, v_q4 kernels) | default-on | KEEP | claude | 560c2da5d (Claude) |

#### dp4a-fa-decode

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0031 | DP4A Q.K decode / MTP-verify route (<128 queries) for q8_0 K and q8_0/q4_0 V with a KV gat | default-on | REWORK | claude | 0841325b4 (Codex) |
| 0044 | launch_bounds minimum blocks for the DP4A tiles (2 for q8 ncols2=8, else 3) | build-time | KEEP | claude |  |
| 0123 | DP4A verify/decode tile prefetches the next K tile's raw words (q4_0 / iq4_nl K, ncols2=8, | build-time | KEEP | claude | 84ac8f22f (Claude) |

#### dp4a-fa-gqa6-fold

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0024 | GQA-6 fold layout: six real heads packed into the 8-column tile for 1-3 token q8_0 decode  | default-on | KEEP | claude |  |
| 0067 | long-context GQA-6 decode on the DP4A tile using the 0024 fold layout | default-on | REWORK | claude | 84ac8f22f (Claude) |

#### dp4a-fa-lowbit

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0111 | low-bit KV (q4_0/q4_1/q5_0/q5_1/iq4_nl, mixed with q8_0) on the Pascal DP4A decode/verify/ | default-on | KEEP | claude | 560c2da5d (Claude), 84ac8f22f (Claude), f96062930 (Claude) |
| 0111b | low-bit K loader decodes two nibble words per 32-bit load | default-on | MERGE INTO 0111 | claude |  |
| 0111c | low-bit V tile loader loads each byte once (commit pair with 0111d) | default-on | MERGE INTO 0111 | claude |  |
| 0111d | low-bit V loader: one 4-byte load yields both nibble halves (8 elements) | default-on | MERGE INTO 0111 | claude |  |
| 0196 | IQ4_NL decode on the 0111 DP4A route from 1024 KV rows (gate bypass) | reverted | ARCHIVE | claude |  |
| IQ4NL-PACK-PAIR | opt-in fused IQ4_NL K/V tile preparation for DP4A attention, paired nibble loads, grid by  | new | NEEDS HARDWARE | both | 7ba729c7a (Codex), 8affee597 (Codex), a49604330 (Claude) |
| lp111-template-instances | fattn-tile-lp111-k{q8_0,q4_0,q4_1,q5_0,q5_1,iq4_nl}.cu: 34 lp111_launch_decode<kt,vt> inst | build-time | KEEP | claude |  |

#### dp4a-fa-prefill

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0027 | DP4A prefill kernel (lpdp4a_tile, int8 Q blocks, FP32 softmax) for head 256 q8_0 K/V, >=12 | default-on | REWORK | claude | 84ac8f22f (Claude), f96062930 (Claude) |
| 0050 | V8T pre-pass: V re-quantised per (32-key tile, dim) and transposed so P.V runs in DP4A | default-on | MERGE INTO 0111 | claude | 84ac8f22f (Claude) |
| 0073 | K8T pre-pass: q8_0 K copied once per call into the 0027 shared-memory tile layout (aligned | build-time | MERGE INTO 0111 | claude | 84ac8f22f (Claude) |
| 0130 | DP4A prefill tiles with ncols2<8 (GQA 6) use min 2 blocks/SM (no spills) | build-time | KEEP | claude |  |

#### dp4a-fa-prefill-staged

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| GGML_CUDA_PASCAL_DUAL_KV_STAGING | opt-out for #32/#34/#35 staged Q8 prefill | default-on | KEEP | claude | fbea50c53 (Claude) |
| GGML_CUDA_PASCAL_IQ4_NL_STAGED_PREFILL | opt-out for #37 staged IQ4_NL-V prefill | default-on | KEEP | claude | fbea50c53 (Claude) |
| PR#32 | staged V8T prefill (separate shared buffer, one barrier fewer) for q8/q8, GQA 6/8, 1024 qu | default-on | KEEP | claude | 002367861 (Claude), 0841325b4 (Codex) |
| PR#33 | integration merge of #32 staged prefill with #30/#31 short-query decode | default-on | MERGE INTO PR#32 | claude |  |
| PR#34 | staged prefill reuses the tile's raw score maximum for the Q8 probability scale (one warp  | default-on | MERGE INTO PR#32 | claude |  |
| PR#35 | raise the staged Q8 prefill cap from 131072 to 262144 KV rows | default-on | NEEDS HARDWARE | claude | 002367861 (Claude), fbea50c53 (Claude) |
| PR#37 | staged-V prefill for IQ4_NL V (K q8_0 or iq4_nl), same gate as #32 | default-on | KEEP | claude | 002367861 (Claude), 0841325b4 (Codex) |

#### dp4a-fa-short-tiles

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| GGML_CUDA_PASCAL_Q8_SHORT_TILES | opt-out flag for the #30 1/2-query tiles (q8 and lp111) | default-on | KEEP | claude |  |
| GGML_CUDA_PASCAL_Q8_VERIFY_TILES | opt-out flag for the #31 3-query tile | default-on | KEEP | claude |  |
| PR#30 | 8/16-column DP4A tiles for 1-2 query q8_0 decode at KV>=8192 (GQA 6/8) | default-on | REWORK | claude |  |
| PR#31 | 24-column 8-warp DP4A tile for exactly 3 queries (MTP verify) | default-on | KEEP | claude |  |

#### fa-allocator

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0108 | allocator: do not reserve F16 K/V workspace for the native DP4A prefill routes (opt-in) | opt-in | NEEDS HARDWARE | claude |  |
| 0162 | one predicate (lp31_decode_eligible) shared by the 0031 launcher and the allocator, so no  | default-on | MERGE INTO 0031 | claude | 0841325b4 (Codex) |
| PASCAL-POLICY | one shape policy header (pascal-attention-policy.h) for the DP4A decode and staged prefill | new | KEEP | codex | 0841325b4 (Codex) |
| PR#28 | avoid unused F16 workspace in Pascal Q8 prefill (lp27_prefill_eligible shared with allocat | opt-in | MERGE INTO 0108 | claude |  |

#### fa-kernel-select

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0079 | 1-2 token batches with a quantized KV use the lab tile/DP4A kernels instead of vec when th | default-on | KEEP | claude |  |
| FATTN-VEC-PACKED-KQ | build opt-in: packed warp sums for the FA vec KQ dot products, same bits, more registers f | new | NEEDS HARDWARE | claude | e2522d468 (Claude) |

#### fa-launch-common

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0022 | F16 K/V (vision) launches start at parallel_blocks=1 when the KV-split fp32 temporary woul | default-on | KEEP | claude |  |
| upstream-34597 | FA mask scan reads a mask shared by every sequence (fastmodulo(sequence, ne33)) | default-on | KEEP | claude |  |

#### fused-q8-tile

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0051 | head 512 on the fused q8_0 FP32 tile (Gemma task models) | default-on | KEEP | claude |  |
| 0051f | fold commit that brought 0051 (head-512 fused q8 FA) from the small-model server tree into pascal | default-on | MERGE INTO 0051 | claude |  |
| fused-q8 | GGML_CUDA_TILE_FUSED_Q8*: fused q8_0 (and q4_0 V) loads in the forked FP32 tile kernel lpt | default-on | KEEP | claude |  |

#### qsa-sparse-fa

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0172 | sparse (QSA, n_kv_max>0) masks: per-(query tile, 32-cell) live flags and the DP4A kernels  | default-on | KEEP | claude | 84ac8f22f (Claude) |
| 0172-live-tiles | named work: 0172 sparse-mask live tiles in the DP4A kernels | default-on | MERGE INTO 0172 | claude |  |
| 0172b | declare the live-tile pool buffer before dst_tmp (VMM pool frees LIFO) | default-on | MERGE INTO 0172 | claude |  |
| 0186 | sparse masks keep the 0172 live tiles for prompt ubatches >= 1024 rows (they used to lose  | default-on | REWORK | claude | 84ac8f22f (Claude) |

### Fusion, meta backend and collectives

65 entries in 29 families. KEEP 39, MERGE 17, NEEDS HARDWARE 7, REMOVE AFTER PROOF 1, ARCHIVE 1.

#### alloc-arena

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0188 | shared compute arena: schedulers whose graphs never overlap borrow one set of compute buff | default-on | KEEP | claude |  |

#### concat

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0025 | packed-row CONCAT path for narrow (ne0<=32, ne1>=128) dim-0 concats | default-on | KEEP | claude | 1fd816f98 (Claude) |

#### cuda-graphs

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0006 | CUDA graphs enabled on Pascal (cut-off Volta -> Pascal) | default-on | KEEP | claude |  |

#### delta-net-graph

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0119 | build the rs-replay conv input time-major (one strided concat, no transpose copy) | default-on | KEEP | claude |  |

#### diagnostics

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0181 | GGML_CUDA_GRAPH_DEBUG names every brand-new CUDA graph | diagnostic-only | KEEP | claude |  |
| DISPATCH-TRACE | GGML_CUDA_DISPATCH_TRACE: per-node dispatch, fusion, in-place and all-reduce path log, DT- | diagnostic-only | KEEP | claude | 2039e2dc2 (Claude) |
| GGML_CUDA_LAUNCH_COUNT | kernel-launch counter per graph compute (CUDA + per meta compute) | diagnostic-only | KEEP | claude |  |
| GGML_CUDA_POOL_LOG | log every CUDA pool growth (vmm and legacy pools) | diagnostic-only | KEEP | claude | 1fd816f98 (Claude) |
| GGML_META_DEBUG | meta debug: split-state dump (upstream) + per-compute plan hit/miss log (fork) | diagnostic-only | KEEP | claude |  |

#### fusion-gate

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0193 | qwen4exp linear-attention gate chain (ADD->softplus->MUL [+ sigmoid beta]) in one kernel | opt-in | NEEDS HARDWARE | claude |  |
| FUSE-STRIDED-GATE | opt-in CONT(strided view) -> UNARY -> MUL in one launch (gated-attention output gate) | new | NEEDS HARDWARE | claude | 3cd839df6 (Claude) |

#### fusion-gated-norm

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0023 | RMS_NORM -> MUL -> SILU(gate) -> MUL in one kernel (GDN output norm), original reduction o | default-on | KEEP | claude | 1fd816f98 (Claude) |
| 0023b | sigmoid-gated variant of 0023 (Qwen4 GDN output norm), same kernel with op_sigmoid | default-on | MERGE INTO 0023 | claude |  |
| 0023c | 0023 accepts a row-strided gate view | default-on | MERGE INTO 0023 | claude |  |
| 0023d | 0023 kernel also writes the Q8_1 activation of the following ssm_out MMVQ (128 columns, sm | default-on | MERGE INTO 0023 | claude |  |

#### fusion-hc

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0190 | qwen4exp hc combine (SIGMOID->SCALE->DSV4_HC_POST) fused into the next norm+Q8_1 kernel | opt-in | NEEDS HARDWARE | both | 1fd816f98 (Claude), b423d0a84 (Codex) |
| 0191 | DSV4_HC_PRE also writes the Q8_1 activation for its MMVQ consumers | opt-in | NEEDS HARDWARE | claude |  |

#### fusion-kd

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| FUSE-VIEW-SUM | opt-in CONT -> ADD of strided slices [-> SCALE] in one launch (sum or mean over slices) | new | NEEDS HARDWARE | claude | 3cd839df6 (Claude) |
| kd-fuse (fusion part) | sm_61 decode fusions: scale+silu+Q8, norm+Q8, shared-expert tail, GLU+Q8 (fusion.cu matche | default-on | KEEP | claude | 1fd816f98 (Claude) |

#### fusion-norm

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0017 | residual ADD -> RMS_NORM -> MUL(weight) in one kernel, ADD result kept | default-on | KEEP | claude |  |

#### fusion-q8-share

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0018 | one Q8_1 activation shared by every MMVQ consumer of the same input (dense groups up to 8, | default-on | KEEP | claude | 1fd816f98 (Claude) |
| 0148 | 0018 groups also for single-column (decode) consumers | default-on | MERGE INTO 0018 | claude |  |
| 0192 | two dense MMVQs of one 0018 group in one launch (fusion part: group recording) | opt-in | NEEDS HARDWARE | claude |  |

#### gdn-fusion

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| upstream-33868 | GDN conv-state / conv-history / prologue fusions (port, opt-in) | opt-in | KEEP | claude |  |

#### gdn-prefill

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0049 | chunked gated-delta-net prefill scan for GPUs without the MMA path (>=256 tokens, D=128, g | default-on | KEEP | claude | 1fd816f98 (Claude) |

#### gdn-replay

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0122 | rs-replay GDN without input stores: replay launch then the 85-register plain kernel in pla | default-on | KEEP | claude | 1fd816f98 (Claude) |

#### ggml-ops

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| leejet-ops | leejet ggml ops: QUANTIZE_I8_CONVROT + I8 tensorwise matmul, F8_E5M2 type, SAGE_ATTN, SOL_ | dead | KEEP | claude |  |

#### host-wait

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0182 | spin-then-yield in the 0170 pool/waiter; GGML_CUDA_SCHED device schedule flag | default-on | KEEP | claude |  |

#### inkling

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0144 | Inkling decode depth-mix split over the hidden dimension | default-on | KEEP | claude | 1fd816f98 (Claude) |
| 0152 | PAD -> MUL_MAT -> SUB relative-position bias table in one kernel | default-on | KEEP | claude | 1fd816f98 (Claude) |
| inkling-short-conv-pr39 | Inkling short-conv fusion allowed with in-place one-token history on sm_61 | default-on | KEEP | claude |  |

#### lightning-indexer

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0174 | small-batch lightning indexer over IQ4_NL k-pool rows, one key per thread, bit-exact | default-on | KEEP | claude |  |
| 0174b | one token per block + smaller blocks for short contexts | reverted | ARCHIVE | claude |  |
| 0174c | back to one block per key range with token loop, 8-byte row loads, from 1024 pools up | default-on | MERGE INTO 0174 | claude |  |

#### meta-alloc

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0187e | meta buffer type: min free memory of its devices; failed simple allocation returns NULL in | default-on | KEEP | claude |  |

#### meta-input-staging

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0169 | deferred upload of small MIRRORED compute-buffer inputs, staged on the host and uploaded a | default-on | KEEP | claude |  |
| 0169b | one scatter kernel per GPU uploads all staged inputs (mode 2) | default-on | MERGE INTO 0169 | claude | 1fd816f98 (Claude) |
| 0169c | one H2D DMA of packed inputs + per-GPU segment table into a VRAM staging buffer, scatter r | default-on | MERGE INTO 0169 | claude |  |
| 0169d | no flush in meta synchronize | default-on | MERGE INTO 0169 | claude |  |
| 0169e | stage only inputs <= GGML_META_LP169_MAX; direct writes flush staged ones only on range ov | default-on | MERGE INTO 0169 | claude |  |
| 0169f | ring of 8 pinned/VRAM staging slots; a flush waits only for the slot it reuses | default-on | MERGE INTO 0169 | claude |  |

#### meta-io

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0120 | single-row get/set of per-head split tensors: one strided copy per GPU and segment | default-on | KEEP | claude |  |

#### meta-lanes

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0090 | split-overlap lanes: two meta backends alternate ubatches >=64 tokens so one AllReduce ove | opt-in | KEEP | claude |  |

#### meta-launch

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0170 | concurrent per-device graph launch: worker threads launch devices 1.. while main thread la | default-on | KEEP | claude |  |
| 0170b | GGML_META_LP170=3: each device thread enqueues its whole sequence including its half of ev | opt-in | REMOVE AFTER PROOF | claude |  |
| 0170c | mode 3 spin barrier after each AllReduce half (fixes the 0170b lazy-module-load deadlock) | opt-in | MERGE INTO 0170b | claude |  |
| 0170d | GGML_META_LP170 default 2 | default-on | MERGE INTO 0170 | claude |  |
| 0170e | launch threads only for decode-sized graphs (first AllReduce tensor <= GGML_META_LP170_MAX | default-on | MERGE INTO 0170 | claude |  |

#### meta-plan-cache

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0185b | plan-by-graph relabels only buffers the graph uses now (fix use of freed buffers) | default-on | MERGE INTO 0185 | claude |  |
| upstream-27173 | meta per-graph subgraph plan cache (16 plans, per-uid shadows) | default-on | KEEP | claude |  |

#### meta-split-state

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0007 | split-state cache: a tensor whose bytes changed refreshes only its own entry when its spli | default-on | KEEP | claude |  |
| 0057 | split-state cache as unordered_map, single lookup, GGML_BACKEND_META_MAX_DEVICES 16->4 | build-time | KEEP | claude |  |
| 0153 | VIEW that trims the tail of an axis-0 split keeps exact per-device sizes | default-on | KEEP | claude |  |
| 0153c | per-device strides for exact padding-trim views | default-on | MERGE INTO 0153 | claude |  |
| 0188b | resolve split-state sources iteratively (no unbounded recursion after a cache clear) | default-on | KEEP | claude |  |

#### p2p-allreduce

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0029 | one-shot direct-P2P FP32 all-reduce for small tensors on 2 GPUs (replaces NCCL for decode- | default-on | KEEP | claude |  |
| 0077 | direct-P2P int8 (32-elem groups, fp16 scale) all-reduce for large FP32 tensors (prefill),  | default-on | KEEP | claude |  |
| 0077b | 0077 enabled for dense models too, quantisation mode per architecture | default-on | MERGE INTO 0077 | claude | 1fd816f98 (Claude) |
| 0081 | 16-byte (float4) P2P payload in the 0029 kernel | default-on | MERGE INTO 0029 | claude | 1fd816f98 (Claude) |
| 0091 | copy-engine transport for the 0077 int8 all-reduce (quantize, cudaMemcpyPeerAsync, combine | opt-in | NEEDS HARDWARE | claude |  |
| 0165 | exact FP32 all-reduce mode for the tensor-split vision projector (no BF16, no 0077 int8) | default-on | KEEP | claude |  |
| 0199 | in-kernel P2P flag wait gives up after ~16 s, process aborts at the next synchronize | default-on | KEEP | claude |  |

#### pad

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0146 | PAD with narrow rows: one thread per dst element over the flattened dst | default-on | KEEP | claude | 1fd816f98 (Claude) |

#### set-rows

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0158 | IQ4_NL SET_ROWS with one warp per 32-value block (KV-cache writes), bit-identical | default-on | KEEP | claude | 1fd816f98 (Claude) |

#### state-copy

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0124 | deferred per-device stream syncs for batched host state copies (CUDA side) | default-on | KEEP | claude |  |

### Host side (context, KV planning, MTP, sampling, server, placement)

109 entries in 38 families. KEEP 52, MERGE 24, NEEDS HARDWARE 15, ARCHIVE 11, REWORK 3, UPSTREAM REPLACED 3, REMOVE AFTER PROOF 1.

#### absent

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0001 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0002 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0003 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0012 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0016 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0019 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0020 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0021 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0026 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0028 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |
| 0030 | no source marker, no commit, no branch | absent | ARCHIVE | claude |  |

#### adaptive-ubatch

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0175 | adaptive ubatch for any model: reserve --ubatch-reserve N at full context, measure the KV  | opt-in | KEEP | claude | 0f8af7789 (Codex), d8bd7805f (Claude), 921f97079 (Claude) |
| 0175b | candidates in steps of res/2; batch bound taken once from the reserve split; table at WARN | opt-in | MERGE INTO 0175 | claude |  |
| 0175c | single-sequence ubatch table (stream-capped measurement) for non-unified caches | opt-in | MERGE INTO 0175 | claude |  |
| KV-UNIFIED-SIZING | --kv-unified on an indexer model: buffers sized as the per-sequence cache (n_kvu_floor) an | default-on | KEEP | claude |  |
| UB-KV-BUDGET | LLAMA_UB_KV_BUDGET / LLAMA_UB_KV_MIN_CTX: halve n_ubatch until n_ubatch * n_kv <= budget ( | opt-in | MERGE INTO 0175 | claude |  |
| UB-SPEED-TABLE | LLAMA_UB_SPEED_TABLE: per-GPU-set table caps each prompt batch ubatch by its KV end, measu | new | NEEDS HARDWARE | claude | 921f97079 (Claude) |

#### checkpoint-server

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0093 | skip re-copying a just-restored checkpoint; no own checkpoint for a last user message near | default-on | KEEP | claude |  |
| 0121 | drop the 4 + n_ubatch checkpoint (now only under -sm tensor) | default-on | KEEP | claude |  |

#### checkpoint-state

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0092 | pinned staging buffer for host-side sequence state reads/writes; THP-aligned checkpoint ve | default-on | KEEP | claude |  |
| 0124 | state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy | default-on | KEEP | claude |  |
| STATE-CKPT-FLAGS | LLAMA_STATE_* and LLAMA_CKPT_* switch family (0092/0093/0121/0124) | default-on | REWORK | claude |  |

#### decode-slots

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0085 | per-shape schedulers (slots) for MTP draft shapes; optional main-decoder shapes | default-on | REWORK | claude | d8bd7805f (Claude) |
| 0185 | LLAMA_LP0085_MAIN=2: every decode-sized main batch (1..8 tokens, any output count) gets a  | opt-in | MERGE INTO 0085 | claude | d8bd7805f (Claude) |
| 0185c | 0085 slots are per 0090 lane; sched_active cleared on scheduler reuse and lane switch | default-on | MERGE INTO 0085 | claude |  |
| 0187 | reserve the main-decoder slots at load inside a per-device budget; decode only hands out r | opt-in | NEEDS HARDWARE | claude |  |
| 0187b | size each slot before allocating (reserve_size), one batch size per slot, within the budge | opt-in | MERGE INTO 0187 | claude |  |
| 0187c | keep the reserved slots across a later reserve on the same scheduler | opt-in | MERGE INTO 0187 | claude |  |
| 0187d | reserve the slots for all sequences (n_tokens rounded up to n_seq_max) | opt-in | MERGE INTO 0187 | claude |  |
| 0187e | --fit probes and every tensor-split reserve refuse a compute buffer the GPUs cannot hold ( | default-on | KEEP | claude |  |
| 0188 | reserved decode slots share one compute arena (ggml_gallocr arena) | opt-in | MERGE INTO 0187 | claude |  |
| 0198 | LLAMA_LP0187_KV=N: reserve decode slots for a capped KV length, main scheduler above it; r | opt-in | NEEDS HARDWARE | claude |  |

#### delta-net

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0119 | replay conv input built time-major (one strided concat into the ssm_conv layout) | default-on | KEEP | claude |  |

#### device-sampling

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0066 | GPU top-k candidate lists under tensor split + lazy full-logits fetch | default-on | KEEP | claude |  |
| 0135 | GPU top-k also for reduced-vocab MTP draft heads (lists map draft rows to ids) | default-on | KEEP | claude |  |
| 0140 | sampler chain + speculative verify on the devices (vLLM-parity placement) | default-on | KEEP | claude | d8bd7805f (Claude) |
| 0140c | verify-request state (lp140c) of the next lp140 run | default-on | MERGE INTO 0143 | claude |  |
| 0141 | copy deferred logits rows before the next ubatch reuses them | default-on | KEEP | claude |  |
| 0143 | rejection sampler of a speculative verify on the devices | default-on | KEEP | claude |  |
| 0149 | LLAMA_LP140_DEBUG bail diagnostics (lp149_dbg / lp149_chain) | diagnostic-only | MERGE INTO 0140 | claude |  |
| 0164 | device sampling on one non-meta CUDA backend (separate drafts, -sm none/layer) | default-on | KEEP | claude | d8bd7805f (Claude) |
| 0164b | single-GPU lists = the pair merged count; backend-sampled rows counted apart | default-on | MERGE INTO 0164 | claude |  |

#### dflash

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0155 | DFlash/DSpark drafts gather target features from a row-bucketed view | default-on | KEEP | claude |  |

#### diagnostics

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0183 | LLAMA_GRAPH_REUSE_DEBUG names every graph rebuild | diagnostic-only | KEEP | claude |  |

#### draft-length

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0138 | context-dependent MTP draft length cap | opt-in | KEEP | claude |  |
| DRAFT-NMAX-LONG | LLAMA_DRAFT_NMAX_LONG / _CTX | opt-in | MERGE INTO 0138 | claude |  |
| SPEC-N-ADAPT | adaptive MTP draft length (--spec-draft-n-adapt) + LLAMA_SPEC_N_ADAPT tuning | opt-in | KEEP | claude |  |

#### draft-placement

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0160 | with -sm tensor a separate draft is split over the target devices; fallback to one card | default-on | KEEP | claude |  |
| DRAFT-PIN | LLAMA_DRAFT_PIN=1 keeps upstream's pinned single-device draft | opt-in | MERGE INTO 0160 | claude |  |

#### graph

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0004 | no-cache attention: pad the mask only for head size >= 512; skip ggml_pad of K/V when n_kv | default-on | KEEP | claude |  |

#### history

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| DUP-PAIRS | duplicated commit pairs (parallel cherry-picks later merged) | default-on | KEEP | claude |  |

#### hybrid-idx

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0171 | k-pool mark generations kept in the memory (one vector per idx cache), not rebuilt per bat | default-on | KEEP | claude |  |
| 0171b | diagnostic LLAMA_LP171=0: old per-context marks for an A/B in one binary | diagnostic-only | REMOVE AFTER PROOF | claude |  |
| IDX-POOLED-COMPACT | LLAMA_IDX_POOLED_COMPACT: pooled indexer keys in a per-layer store with one row per pool | opt-in | NEEDS HARDWARE | claude |  |

#### kv-cache

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0014 | seq_rm with seq_id < 0 scans only [used_min, used_max_p1) per stream | default-on | KEEP | claude |  |

#### kv-pad

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0184 | pad n_kv / k-pools of decode-sized batches coarsely (fewer rebuilds) | opt-in | NEEDS HARDWARE | claude |  |
| 0184b | decode pad grows with the length (1/8, power of two, 256..LLAMA_KV_PAD_DECODE) | opt-in | MERGE INTO 0184 | claude |  |

#### kv-plan

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0112 | measured KV capacity planning on the real devices (-c 0, --fit on, tensor split or --fit-u | default-on | KEEP | claude | fa6b90349 (Codex) |
| 0113 | KV planner adds slots while each keeps >= 90% of the trained context | default-on | KEEP | claude |  |
| 0167 | kv-plan loads a separate draft model for its probes; speculative init takes it over | default-on | KEEP | claude |  |
| FIT-LAZY | --fit-lazy: KV planner counts the lazy 0085 slot buffers | opt-in | KEEP | claude |  |

#### kv-pool

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| KV-PAGED | LLAMA_KV_PAGED: decode/verify gathers each chat's own cells from a shared pool | opt-in | NEEDS HARDWARE | claude |  |
| KV-POOL-SCHED | --kv-pool-sched / --kv-pool-watermark: vLLM-style admit/queue/swap for a shared KV pool | opt-in | NEEDS HARDWARE | claude | d0802a79d (Codex), fa6b90349 (Codex) |
| KV-POOL-SPEC-RESERVE | shared KV pool reserves the next speculative step by the active draft depth, not the whole | new | NEEDS HARDWARE | codex | d0802a79d (Codex) |

#### meta-split-state

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| P6000-SPLIT | -sm tensor splits by total memory when the GPUs differ by more than 1/16 (P5000 + P6000);  | new | NEEDS HARDWARE | claude | 7ad9043a4 (Claude) |

#### mtmd-split

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0163 | tensor-split projector with -sm tensor | default-on | KEEP | claude |  |
| 0165 | mtmd side: split projector all-reduces in exact FP32 | default-on | MERGE INTO 0163 | claude |  |

#### mtp-chain

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0137 | MTP draft chain on the devices (stage A: draft-vocab embedding table; stage B: chained ste | default-on | KEEP | claude | d8bd7805f (Claude) |
| 0137b | stage B on-device pick/feed/results state (lp137b) + opt-in pick/sample/results optimisati | default-on | KEEP | claude |  |
| 0137c | model side: a chained draft step reads its token row + hidden state from device tensors | default-on | MERGE INTO 0137 | claude |  |
| 0159 | 0137 for qwen4exp: draft-vocab rows + n_embd_out-wide hidden state on the devices | default-on | MERGE INTO 0137 | claude |  |
| 0161 | stage B only on a tensor-split draft (refuse a single-device draft before any chained deco | default-on | MERGE INTO 0137 | claude |  |
| MTP-OPT | LLAMA_MTP_OPT_* experiments + LLAMA_MTP_FOLD_MAX + LLAMA_MTP_STEP_TIMING | opt-in | NEEDS HARDWARE | claude |  |

#### mtp-draft

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| UP-31750 | KV-only graphs for MTP draft catch-up (build_attn_kv_store) | default-on | KEEP | claude |  |
| UP-33767 | opt-in: no pipeline parallelism for the MTP draft context | opt-in | NEEDS HARDWARE | claude |  |

#### mtp-draft-kv

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| MTP-CTX-FIT | LLAMA_MTP_DRAFT_CTX_FIT: size the draft context to the KV window | opt-in | KEEP | both | c8b5aea5c (Codex), fa6b90349 (Codex) |
| MTP-KV-WINDOW | MTP draft KV window (keep last N positions per sequence in the draft context) | opt-in | KEEP | claude | c8b5aea5c (Codex) |

#### mtp-draft-vocab

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0045 | reduced-vocabulary MTP draft head: logits extraction + row split like output.weight + LLAM | default-on | KEEP | claude |  |
| 0058 | remember logits rows already holding the -inf draft pattern (no refill per step) | default-on | MERGE INTO 0045 | claude |  |

#### mtp-host

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0126 | one synchronize for the MTP nextn rows of a prompt batch (nosync getter) | default-on | KEEP | claude |  |

#### placement

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| PLE-TENSOR-GATHER | research switch: GPU reads of the mapped PLE table under -sm tensor | new | REWORK | codex | 6b41bbb52 (Codex), a8796731c (Codex), abca4e011 (Codex) |
| PLE-UVA | Qwen4 PLE table in mapped pinned host memory, gathered on the GPU | opt-in | NEEDS HARDWARE | claude | 6b41bbb52 (Codex), abca4e011 (Codex), 2039e2dc2 (Claude) |
| QWEN4-IDX-UNMIRROR | indexer cache of a layer on one device (devices alternate by layer) | opt-in | NEEDS HARDWARE | claude |  |
| QWEN4-SPLIT-SHEXP | see 0179 | default-on | MERGE INTO 0179 | claude |  |

#### qsa

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0173 | QSA: small batches score k-pool rows in place (no full-context gather per layer) + diagnos | default-on | KEEP | claude |  |
| QSA-PREFIX-BYPASS | upstream PR #33873: skip the QSA indexer while every live pool fits in top-k | opt-in | NEEDS HARDWARE | claude |  |

#### qsa-chunk

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0176 | QSA scores/selects/attends per token chunk inside a large ubatch | opt-in | NEEDS HARDWARE | claude | d8bd7805f (Claude) |
| 0176b | chunks only for single-stream ubatches | opt-in | MERGE INTO 0176 | claude |  |
| 0176c | chunks only at short KV (LLAMA_QSA_CHUNK_KV) | opt-in | MERGE INTO 0176 | claude |  |
| 0176d | QSA chunks opt-in (default 0) | opt-in | MERGE INTO 0176 | claude |  |

#### qwen4exp

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| UP-33778 | normalize the MTP hidden input over the full hc*n_embd width | default-on | UPSTREAM REPLACED | claude |  |

#### sampling-cpu

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0005 | CPU top-k prefilter when the chain starts with top-k | default-on | KEEP | claude |  |
| 0015 | AVX2 skip-below helper for the 0005 prefilter (runtime dispatch) | default-on | KEEP | claude |  |
| 0056 | caller decides whether the prefilter may be used; grammar/reasoning-budget first pass gets | default-on | KEEP | claude |  |
| 0131 | keep the top-k shortcuts under a ban-only (-inf) logit bias | default-on | KEEP | claude |  |

#### server

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| NO-CHAT-INPUT-SPECIAL | --chat-input-special / --no-chat-input-special | default-on | UPSTREAM REPLACED | claude |  |
| UP-33777 | clear the prompt of slots aborted by a failed decode | default-on | UPSTREAM REPLACED | claude |  |

#### server-batching

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0136 | prompt-token budget while another slot generates | opt-in | KEEP | claude |  |

#### server-prompt-cache

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0059 | disk tier for the server prompt cache | opt-in | KEEP | claude |  |

#### spec-sync

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0200 | a step without a draft waits for the draft context's catch-up decode (no overlapping all-r | default-on | KEEP | claude |  |

#### speculative

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| SPEC-SELECT | --spec-select: per-step choice between n-gram and model drafts | opt-in | KEEP | claude |  |

#### split-overlap

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0157 | split overlap (0090) allowed with input-layer tensor overrides (PLE table on CPU) | default-on | KEEP | claude |  |

#### tensor-split-rules

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0150 | split granularity that splits a segment evenly (Inkling 1152 = 9x128) | default-on | KEEP | claude |  |
| 0153 | model side: Inkling output head split again instead of mirrored | default-on | KEEP | claude |  |
| 0179 | split the Qwen4 shared expert across devices (gate/up rows, down columns) instead of mirro | default-on | KEEP | claude |  |
| 0180 | LLAMA_SPLIT_FORCE regex override + split report at load | default-on | KEEP | claude |  |

#### vllm-parity

| id | title | live | disposition | classified by | commits |
|---|---|---|---|---|---|
| 0053 | vLLM min_tokens/bad_words/spaces_between_special bans; p==0 candidates skipped in dist | default-on | KEEP | claude |  |
| 0054 | vLLM output extras: repetition_detection, stream_interval, logprob_token_ids, prompt_token | default-on | KEEP | claude |  |
| 0055 | vLLM structural_tag, prompt_logprobs, mm_processor_kwargs/media_io_kwargs pixel/fps limits | default-on | KEEP | claude |  |

### Numbers with no trace (ARCHIVE)

0033, 0034, 0035, 0039, 0040, 0041, 0042, 0043, 0046, 0047, 0048, 0052, 0060, 0064, 0065, 0069, 0074, 0075, 0076, 0078, 0082, 0086, 0087, 0088, 0089, 0094, 0095, 0096, 0097, 0098, 0099, 0100, 0101, 0102, 0103, 0104, 0105, 0106, 0107, 0109, 0110, 0114, 0115, 0116, 0125, 0127, 0128, 0129, 0132, 0133, 0134, 0139, 0142, 0147, 0151, 0154, 0156, 0168, 0177, 0178, 0189, 0194, 0195, 0197.

## P6000 (GP102)

- P6000 is cc 610 like P5000 (30 SMs vs 20, 24 GiB vs 16, 3 MiB L2 vs 2), so every sm_61 kernel and DP4A path dispatches the same way. Device code reads SM count, shared memory and free memory per device at run time; Codex's pack-pair grid also sizes by SM count.
- kv-plan probes each device and takes the minimum, so a mixed pair is sized by the 16 GiB card unless -ts says otherwise.
- Gap fixed by Claude (7ad9043a4): with -sm tensor and no -ts the split was equal, leaving 8 GiB of a P6000 unused next to a P5000. It now splits by total memory when the cards differ by more than 1/16. LLAMA_SPLIT_TENSOR_AUTO=0 or -ts restores the old split.
- The mmvq-kt launch tables were measured on P5000; re-sweep on P6000 (plan section 6b).
- No P6000 has run any of this yet.

## Fusions

Already fused on pascal: scale + silu into MMVQ, the hc gate and hc_post, the shared-expert tail, short-conv taps, the MoE weighted sum. Claude added two opt-ins named by what they compute: CONT(strided view) -> UNARY -> MUL, and CONT -> ADD of strided slices -> SCALE. Codex added a fused IQ4_NL K/V preparation for DP4A attention. All are off by default and unmeasured end to end.

## Not done

- Attention: remaining LP0024/LP0067/SHORT_TILES/VERIFY_TILES double readers and the 0024/0067 gate merge.
- 0029/0170b rank helper (NCCL only), 0169/0170 mode collapse, 0171b and 0170b removal.
- 0175 vs LLAMA_UB_KV_BUDGET overlap, 0091, 0108 default, 0190-0193.
- Upstream #33868 fusion never matches while 0119 is on by default: pick one.
- pf-rpb, pf-moe-jwide and lab-mmq-pack removal (REMOVE AFTER PROOF).
- qwen4exp crashes test-llama-context with an OpenBLAS build (unexpected graph reallocation); already on pascal, not fixed here.
