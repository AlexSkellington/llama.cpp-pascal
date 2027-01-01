# P6000 audit: what was tuned only on the P5000

Alex_C.T Pascal fork. Reviewer job 5 (issue 62): list every threshold, tile rule, table and memory margin measured on a
P5000 (GP104: 20 SMs, 16 GB, 288 GB/s), say whether it reads the device, and what a P6000 (GP102: 30 SMs, 24 GB, about
432 GB/s) changes. The P6000s come as two equal pairs over P2P, so mixed P5000 + P6000 splits are out of scope.

Both are sm_61: the same registers, shared memory per SM, warp size, DP4A and occupancy rules, so a per-block choice
(warps, rows per block, tile shape, launch bounds) does the same work per SM. What changes is the number of SMs (1.5x),
memory size (1.5x) and bandwidth (1.5x). By the published specs the P6000's boost clock is lower than the P5000's, so
compute grows less than the SM count: a bandwidth-bound decode should gain more than a compute-bound prefill, and
crossovers between a bandwidth-bound and a compute-bound kernel may move a little toward the bandwidth-bound one.

Line numbers are at pascal `97745fcc1`.

## Changed in this PR (follows from the SM count; P5000 unchanged)

| Item | File:line | Value | Now | 20 SMs | 30 SMs |
|---|---|---|---|---|---|
| Chunked GDN scan (0049 v8), smallest grid | `ggml/src/ggml-cuda/pascal/gdn/gdn-chunked.cuh:403`, rule in `pascal/gdn/gdn-gate.h` | 16 blocks ("4 heads under-fill the GPU") | ceil(4/5 x SMs) | 16 (same) | 24 |

`tests/pascal/gdn/test-gdn-gate.cpp` checks every grid size 0..200 against the old rule at 20 SMs and prints the range at
30 SMs (16..40 blocks at 20 SMs, 24..60 at 30). The upper bound (2 x SMs) already read the device.

## Already read from the device (nothing to change)

| Item | File:line | Rule |
|---|---|---|
| MMQ stream-k and tile efficiency | `ggml/src/ggml-cuda/mmq.cuh:1561`, `mmq.cu:816` | waves and fixup from `nsm` |
| MMQ few-column tall split | `ggml/src/ggml-cuda/mmq-few.cu:1109` | rows >= 2 x SMs x tile rows |
| DP4A prefill attention grid (0027) | `ggml/src/ggml-cuda/pascal/fattn/fattn-tile-lpt.cuh:2719` | grid x = min(tiles, 32 x SMs), per device |
| Attention KV split (lp0022) and its memory check | `ggml/src/ggml-cuda/fattn-common.cuh:1627`, `:1630` | 8 x SMs x blocks per SM; free memory - 256 MiB |
| GDN value split, recurrent GDN warps | `gated-delta-net-mma.cu:475`, `gated_delta_net.cu:339` | heads vs SMs |
| Small launches split over K in #106 (0210/0211, not merged yet) | `Alex_C_T_small_tiles`, `Alex_C_T_split_blocks` in #106 | tiles per SM from `nsm`; the `ncols <= 40` and cost weights inside were measured on the P5000 |
| KV planner, fit, auto split | `common/pascal/fit/common-kv-plan.h`, `src/pascal/fit/llama-fit.cpp`, `src/llama-model.cpp:505` | free and total memory read per GPU; equal cards (within 1/16) keep the equal split |
| Adaptive ubatch memory ladder (0175) | `src/pascal/ubatch/llama-ubatch.cpp:133` | measured on the real graph at load |

### The attention split over the cache

`launch_fattn` reads the SM count and the blocks per SM, so decode fills one wave on every card. Two effects of 30 SMs remain. Both can only be
changed by splitting the cache into other parts, which adds the same numbers in another order and changes the last bits of the output, so they stay.

- **Short caches.** 90 blocks over 4,096 cells are 128 tiles: some blocks get 2, others 1, and 71% of the wave is used (computed). From 16,384 cells on it is 94% or more.
- **Prompt batches of 1,024 tokens.** With one K/V head per card, 4 queries per block and 3 blocks per SM the rule takes 7 cache parts at 30 SMs and 3 at 20, since 3 parts fill 94% of
  the waves and the rule wants 95%. Each part is stored and added up once more. The kernel that adds the parts reads 16 of them at a time (machine code, not timed), so their number alone should cost little.

## Measure on the P6000 (no rule follows from the hardware)

| Item | File:line | P5000 value | What 30 SMs / 24 GB can change |
|---|---|---|---|
| MMQ MoE J cap (0013) | `ggml/src/ggml-cuda/mmq.cu:192` | MoE J <= 64 on Pascal | per-tile cost is the same; with more SMs, fewer and wider tiles may win on long prefill. Sweep J 64 vs 128 for MoE prefill |
| MMQ mid-J skip (0032) | `mmq.cu:196` | skip J 56/72/80 unless one tile | tile count per wave changes (16 vs 15 tiles is one wave either way at 30 SMs); re-run the prefill chunk sweep |
| Q8_0 fallback tile J = 128 only above 512 columns (kt-prefill) | `mmq.cu:203` | 512 | crossover depends on waves: may move up at 30 SMs |
| Dense Q6_K short rows J <= 64 (kt-prefill) | `mmq.cu:208` | J <= 64 | same question |
| MoE K-quant launch bounds (0068/0070), IQ4_XS J max | `mmq.cu:322`, `mmq.cuh:228` | 128-thread bounds, LP70_IQ4_JMAX | per-SM choice, expected the same; confirm with one MoE prefill run |
| MMVQ vs MMQ batch crossover, MoE (0062) | `ggml/src/ggml-cuda/mmvq.cu:201` | Q8_0 8, Q6_K 14, rest default | MMVQ is bandwidth-bound and MMQ compute-bound: may move up by a column or two |
| MMVQ vs MMQ batch crossover, dense (0063) | `mmvq.cu:359` | Q4_1, Q2_K 6; rest 8 | same |
| MMVQ warps per type and batch (0010 table) | `ggml/src/ggml-cuda/pascal/mmvq/mmvq-autotune.h:2` | table | per-block choice; matters only where the grid is a few waves (small matrices) |
| MMVQ per-shape launch table (kt, 0166) | `pascal/mmvq/mmvq-kt.cuh:21` | row ranges per card, rows per block | row ranges like 65..260 rows decide how many blocks there are; at 30 SMs a different rows-per-block may fill better. Re-run kt-bench for the listed shapes |
| MoE decode launch (kd-moe), rows per warp, grid order | `pascal/mmvq/mmvq-kd-moe.cuh:11` | KD_MOE_TABLE | grid of experts x rows; re-run kd-bench |
| Small-matrix MMVQ (0072), tiny-K tier (0145) | `pascal/mmvq/mmvq-lp72.cuh:12`, `:21` | 512 rows / 512 K, per-type shapes | small grids: fill changes with SMs |
| F32/F16 decode mat-vec rows per block (kd-mmvf) | `pascal/mmvq/mmvf-kd.cuh:108` | per shape | same |
| Attention: vec kernel only where the tile path needs F16 copies | `ggml/src/ggml-cuda/fattn.cu:802` | tile path for 2-token batches | per-block, expected the same |
| Staged prefill attention band | `pascal/fattn/pascal-attention-policy.h:20` | >= 32768 rows, 1024 queries, <= 262144 rows | depends on tiles per wave and memory: re-check the band |
| Indexer DP4A kernel from 1024 pools (0174c) | `ggml/src/ggml-cuda/lightning-indexer.cu:715` | 1024 pools (4k tokens) | the vec kernel fills the GPU with one warp per key: the crossover may move up |
| P2P all-reduce, decode size (0029) | `pascal/allreduce/p2p-allreduce.cu:167`, `:168` | <= 32768 floats, 8 blocks | bound by the PCIe link and its latency, not the SMs; confirm on the P6000 pair's slots. `GGML_CUDA_LP0029_BLOCKS=sm` sizes it by values and SM count ([allreduce.md](allreduce.md#blocks-by-sm-count)) |
| P2P int8 all-reduce (0077) | `p2p-allreduce.cu:450`, `:451` | <= 6291456 floats, 20 blocks | 20 is the P5000's SM count, but the transfer is link-bound; sweep 20 vs 30 blocks before changing it. `GGML_CUDA_LP0077_BLOCKS=sm` gives every SM the same number |
| Copy-engine all-reduce (0091) | `p2p-allreduce.cu:405` | up to 1024 blocks of 256 threads | grid-stride; expected the same |
| MTP draft lengths and goodput rule | `common/speculative.cpp:1997`, `common/pascal/spec/draft-n-goodput.h:19` | n-max 3 vs 2 by depth, ~45 ms switch cost | draft vs verify cost ratio shifts with faster decode; re-run the goodput sweep |
| Adaptive ubatch speed table | `src/pascal/ubatch/llama-ubatch.cpp:55` (file in `LLAMA_UB_SPEED_TABLE`), `tests/pascal/ubatch/ub_calibrate.py` | rows per model and GPU set | keys name the GPUs, so P5000 rows never match a P6000 pair: without new rows the memory fit alone picks the ubatch. Calibrate one table per model on the pair |

## Fixed margins (absolute, no change needed)

| Item | File:line | Value | Why it stays |
|---|---|---|---|
| Decode slots: keep free per GPU (0187) | `src/pascal/fit/llama-fit.cpp:100` | 768 MiB | guard for allocations made after load, not a share of the card |
| Decode slots: budget (0187) | `llama-fit.cpp:99` | 384 MiB | no longer applied by default (0187f) |
| KV planner verify headroom, stale-plan tolerance | `common/pascal/fit/common-kv-plan.h:554`, `:471` | 64 MiB | fragmentation and run-to-run noise |
| Attention split memory check | `fattn-common.cuh:1630` | 256 MiB | scratch guard |
| Pinned state buffer | `src/llama-context.cpp:4107` | grows in 64 MiB steps | size follows the state |

## Set outside the code

The production settings (context and pool sizes, `LLAMA_UB_KV_BUDGET`, fit targets, caps such as the 643072-cell pool
for Qwen4) were chosen for 16 GB cards and live in the production configuration, which this audit does not read. With
24 GB the planner reads the larger free memory by itself; any fixed caps there need to be raised by hand.

## Sweeps to run when the cards are in

1. MMQ prefill J sweep for the MoE and dense types (0013, 0032, kt-prefill rules).
2. kt-bench / kd-bench for the MMVQ shapes in `mmvq-kt.cuh`, `mmvq-kd-moe.cuh`, `mmvf-kd.cuh`, 0072 and 0145.
3. moebench for the MMVQ/MMQ crossovers (0062, 0063).
4. p2pbench for 0029 and 0077 (blocks and size limits) on the pair's slots.
5. The staged prefill attention band and the indexer crossover.
6. `ub_calibrate.py` for each model on the pair, and the MTP goodput sweep.
