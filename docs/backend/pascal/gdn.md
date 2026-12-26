# gdn: Gated delta net (linear attention) kernels and graph

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/gdn/` for CUDA code, `src/pascal/gdn/` for llama code, tests under `tests/pascal/gdn/`.

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0049 | chunked-gdn-prefill | chunked gated-delta-net prefill scan for GPUs without the MMA path (>=256 tokens, D=128, grid fits <=2 waves) | `GGML_CUDA_LP0049`, `LLAMA_PASCAL_OFF=0049` | yes | default-on |
| 0119 | time-major-conv-replay | build the rs-replay conv input time-major (one strided concat, no transpose copy); replay conv input built time-major (one strided concat into the ssm_conv layout) | `LLAMA_CONV_REPLAY_TIME_MAJOR`, `LLAMA_PASCAL_OFF=0119` | yes | default-on |
| 0122 | gdn-replay-in-place | rs-replay GDN without input stores: replay launch then the 85-register plain kernel in place (>=64 tokens) | `GGML_CUDA_LP0122`, `LLAMA_PASCAL_OFF=0122` | yes | default-on |
| 0222 | gdn-scan-floor-by-sm | Alex_C.T: the chunked GDN scan (0049) runs from 4/5 of the SM count blocks up (16 at 20 SMs, as before; 24 at 30 SMs on a P6000) instead of a fixed 16. The probe fires where the floor differs from 16. Same result bits when the same path runs. | `build: -DPASCAL_BUILD_OFF_0222` | yes | default-on |
| upstream-33868 | fuse-gdn-conv-state | GDN conv-state / conv-history / prologue fusions (port, opt-in) | `GGML_CUDA_GDN_FUSE`, `LLAMA_PASCAL_ON=upstream-33868` | yes | opt-in |
| 0244 | no-replay-in-long-ubatch | Alex_C_T: with drafting, recurrent layers keep the inputs of short ubatches so that rejected tokens can be rolled back. A long prompt ubatch can never be rolled back, but every layer still stored and read these rows. It now builds the same delta net nodes as without drafting. | `LLAMA_PASCAL_OFF=0244` | yes | default-on |

## Switches

Full rows in [switches.md](switches.md#gdn).

- `GGML_CUDA_GDN_FUSE` (off (=1 on)): GDN conv-state / conv-history / prologue fusions (port, opt-in)
- `GGML_CUDA_KTP_GDN_NC` (64): kt-prefill: state columns per block in the gated delta net kernel (32 = opt-in split, within 0.5 %)
- `GGML_CUDA_LP0049` (on): chunked gated-delta-net prefill scan for GPUs without the MMA path (>=256 tokens, D=128, grid fits <=2 waves)
- `GGML_CUDA_LP0122` (on): rs-replay GDN without input stores: replay launch then the 85-register plain kernel in place (>=64 tokens)
- `LLAMA_CONV_REPLAY_TIME_MAJOR` (on (=0 upstream layout)): build the rs-replay conv input time-major (one strided concat, no transpose copy)

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/gdn/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.
