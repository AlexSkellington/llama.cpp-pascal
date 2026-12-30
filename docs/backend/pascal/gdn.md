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

- `GGML_CUDA_PASCAL_GDN` (`off`, `auto`, `nc32`). off bypasses the chunked scan and replay optimization; nc32 requests 32 state columns per scan block.

Use nc32 to request the existing 32-column scan when the chunked path qualifies. The normal per-model and per-batch eligibility rules still apply.
