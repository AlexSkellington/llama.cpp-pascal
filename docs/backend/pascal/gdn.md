# gdn: Gated delta net (linear attention) kernels and graph

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/gdn/` for CUDA code, `src/pascal/gdn/` for llama code, tests under `tests/pascal/gdn/`.

## Patches

From [registry/gdn.json](registry/gdn.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| gdn-kernels | Gdn kernels | Gated delta network prefill, convolution and replay kernels with state preservation. | `GGML_CUDA_PASCAL_GDN`, `LLAMA_PASCAL_OFF=gdn-kernels` | yes | default-on |

Historical IDs and legacy probe aliases

- `gdn-kernels` owns `0049`, `0119`, `0122`, `0222`, `upstream-33868`

## Switches

See the [category switch table](registry/gdn-switches.md).

- `GGML_CUDA_GDN_FUSE` (off (=1 on)): GDN conv-state / conv-history / prologue fusions (port, opt-in)
- `GGML_CUDA_KTP_GDN_NC` (64): kt-prefill: state columns per block in the gated delta net kernel (32 = opt-in split, within 0.5 %)
- `GGML_CUDA_LP0049` (on): chunked gated-delta-net prefill scan for GPUs without the MMA path (>=256 tokens, D=128, grid fits <=2 waves)
- `GGML_CUDA_LP0122` (on): rs-replay GDN without input stores: replay launch then the 85-register plain kernel in place (>=64 tokens)
- `LLAMA_CONV_REPLAY_TIME_MAJOR` (on (=0 upstream layout)): build the rs-replay conv input time-major (one strided concat, no transpose copy)

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/gdn/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `GGML_CUDA_PASCAL_GDN` (`off`, `auto`, `nc32`, `sm-cols`). off bypasses the chunked scan and replay optimization; nc32 requests 32 state columns per scan block; sm-cols runs generation on the step kernel below.

Use nc32 to request the existing 32-column scan when the chunked path qualifies. The normal per-model and per-batch eligibility rules still apply.

### sm-cols: the step kernel for generation (opt-in)

`Alex_C_T_gdn_cols_cuda` in `ggml/src/ggml-cuda/pascal/gdn/alex-c-t-gdn-cols.cuh` takes launches of 1 to 32 tokens on sm_61 cards with
128-wide heads, one gate per head and no state snapshots, with or without the replay of pending tokens and the fused prologue
(`GGML_CUDA_GDN_FUSE=1`). Everything else, prefill included, runs as with `auto`. The results are the same to the last bit.

- A thread runs two state columns and shares the k and q rows, the norms and the gate between them: 16 warps per value head instead
  of 32, each with 72 to 96 registers instead of 84 to 110.
- The blocks have 1, 2 or 4 warps, whichever leaves the busiest SM the least work at the SM count of the card (`gdn-gate.h`).

Warps on the busiest SM, and in how many rounds ("waves") they run because of their registers, before and after, for the kernels with the
replay of pending tokens (an SM holds 16 warps of the old one, 20 or 21 of the new one; an old warp runs 4 columns, a new one 8):

| value heads on the card | 30 SMs (P6000) | 20 SMs (P5000) | 14 SMs (P4000) | 10 SMs (P2200) | 8 SMs (P2000) |
|---|---|---|---|---|---|
| 16 | 20 in 2, now 9 in 1 | 28 in 2, now 13 in 1 | 40 in 3, now 19 in 1 | 52 in 4, now 26 in 2 | 64 in 4, now 32 in 2 |
| 24 | 28 in 2, now 13 in 1 | 40 in 3, now 20 in 1 | 56 in 4, now 28 in 2 | 80 in 5, now 39 in 2 | 96 in 6, now 48 in 3 |
| 32 | 36 in 3, now 18 in 1 | 52 in 4, now 26 in 2 | 76 in 5, now 37 in 2 | 104 in 7, now 52 in 3 | 128 in 8, now 64 in 4 |
| 48 | 52 in 4, now 26 in 2 | 80 in 5, now 39 in 2 | 112 in 7, now 55 in 3 | 156 in 10, now 77 in 4 | 192 in 12, now 96 in 5 |

The state is still loaded and stored as 32 contiguous bytes per column and instruction. Loading it as float4 would give each lane other
rows and so another order of the sums, which changes the last bit of the output.

Checks: `tests/pascal/gdn/test-gdn-gate.cpp` (grid, no card), `test-exact-gdn-mmvf` (output and state bit by bit, and the time of both
kernels), `GGML_CUDA_PASCAL_GDN=sm-cols test-backend-ops -o GATED_DELTA_NET`.
