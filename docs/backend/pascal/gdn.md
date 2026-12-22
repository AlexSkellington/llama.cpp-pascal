# gdn: Gated delta net (linear attention) kernels and graph

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/gdn/` for CUDA code, `src/pascal/gdn/` for llama code, tests under `tests/pascal/gdn/`.

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0049 | chunked gated-delta-net prefill scan for GPUs without the MMA path (>=256 tokens, D=128, grid fits <=2 waves) | default-on | KEEP |
| 0119 | build the rs-replay conv input time-major (one strided concat, no transpose copy) | default-on | KEEP |
| 0119 | replay conv input built time-major (one strided concat into the ssm_conv layout) | default-on | KEEP |
| 0122 | rs-replay GDN without input stores: replay launch then the 85-register plain kernel in place (>=64 tokens) | default-on | KEEP |
| upstream-33868 | GDN conv-state / conv-history / prologue fusions (port, opt-in) | opt-in | KEEP |

## Switches

Full rows in [switches.md](switches.md#gdn).

- `GGML_CUDA_GDN_FUSE` (off (=1 on)): GDN conv-state / conv-history / prologue fusions (port, opt-in)
- `GGML_CUDA_KTP_GDN_NC` (64): kt-prefill: state columns per block in the gated delta net kernel (32 = opt-in split, within 0.5 %)
- `GGML_CUDA_LP0049` (on): chunked gated-delta-net prefill scan for GPUs without the MMA path (>=256 tokens, D=128, grid fits <=2 waves)
- `GGML_CUDA_LP0122` (on): rs-replay GDN without input stores: replay launch then the 85-register plain kernel in place (>=64 tokens)
- `LLAMA_CONV_REPLAY_TIME_MAJOR` (on (=0 upstream layout)): build the rs-replay conv input time-major (one strided concat, no transpose copy)

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/gdn/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.
