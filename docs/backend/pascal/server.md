# server: Server: batching, prompt cache, checkpoints, disk cache

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/server/` for CUDA code, `src/pascal/server/` for llama code, tests under `tests/pascal/server/`.

## Fork-only files that move here

- `tests/test-chat-tool-injection.cpp`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0059 | prompt-cache-on-disk | disk tier for the server prompt cache | `LLAMA_PASCAL_ON=0059` | yes | opt-in |
| 0092 | pinned-state-copies | pinned staging buffer for host-side sequence state reads/writes; THP-aligned checkpoint vectors | `LLAMA_STATE_PINNED`, `LLAMA_PASCAL_OFF=0092` | yes | default-on |
| 0093 | skip-repeated-checkpoints | skip re-copying a just-restored checkpoint; no own checkpoint for a last user message near the prompt end | `LLAMA_CKPT_SKIP_RESTORED`, `LLAMA_CKPT_USER_MIN_GAP`, `LLAMA_PASCAL_OFF=0093` | yes | default-on |
| 0121 | fewer-prompt-checkpoints | drop the 4 + n_ubatch checkpoint (now only under -sm tensor) | `LLAMA_CKPT_DEEP`, `LLAMA_PASCAL_OFF=0121` | yes | default-on |
| 0124 | batched-state-copies | deferred per-device stream syncs for batched host state copies (CUDA side); state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy | `LLAMA_CKPT_TIMING`, `LLAMA_STATE_DEFER`, `LLAMA_STATE_MEMCPY_THREADS`, `LLAMA_PASCAL_OFF=0124` | yes | default-on |
| 0136 | prompt-budget-while-writing | prompt-token budget while another slot generates | `LLAMA_GEN_PROMPT_BUDGET`, `LLAMA_PASCAL_ON=0136` | yes | opt-in |
| 0230 | server-post-spec-warmup | Defer llama-server target warmup until after common_speculative_init() so scheduler reserve, adaptive ubatch table build, prefill/decode/verify CUDA kernels, and MTP/draft context warmup run on the final post-spec graph instead of stalling request 1 (eliminates 1.3-2.1 s cold first-request latency on speculative models; identical greedy outputs). | `LLAMA_SERVER_POST_SPEC_WARMUP`, `LLAMA_PASCAL_OFF=0230`, `LLAMA_PASCAL_OFF=0230` | yes | default-on |
| NO-CHAT-INPUT-SPECIAL | special-tokens-in-chat-input | --chat-input-special / --no-chat-input-special | `LLAMA_PASCAL_OFF=NO-CHAT-INPUT-SPECIAL` | yes | default-on |
| STATE-CKPT-FLAGS | checkpoint-switch-family | LLAMA_STATE_* and LLAMA_CKPT_* switch family (0092/0093/0121/0124) | - | - | part of 0124 |
| UP-33777 | clear-failed-slots | clear the prompt of slots aborted by a failed decode | - | - | in upstream |
| 0245 | background-restore-points | Alex_C_T: saving a restore point no longer stops the devices. The copies to pinned memory are queued behind the last ubatch, the next graph waits for them on the device, and a thread copies them into the restore point. Whoever reads, resizes or frees the restore point waits for it. Falls back to the usual save if a part of the state is not on the devices, there is no pinned stage or the copy stays on the device. | `LLAMA_CKPT_CHECK`, `GGML_CUDA_STATE_READ_NOWAIT`, `LLAMA_PASCAL_OFF=0245` | yes | default-on |

## Switches

Full rows in [switches.md](switches.md#server).

- `LLAMA_ARG_CACHE_DISK_IDLE` (as --cache-disk-idle): env form of --cache-disk-idle: save slot states to the on-disk prompt cache after this many idle seconds
- `LLAMA_ARG_CACHE_DISK_MIB` (as --cache-disk-mib): env form of --cache-disk-mib: size budget in MiB of the whole on-disk prompt cache directory, shared by every 
- `LLAMA_ARG_CACHE_DISK_MIN_TOKENS` (as --cache-disk-min-tokens): env form of --cache-disk-min-tokens: prompts shorter than this are neither saved to nor looked up in the on-di
- `LLAMA_ARG_CACHE_DISK_PATH` (as --cache-disk-path): env form of --cache-disk-path: directory for the on-disk prompt cache (one subdirectory per model file): slot 
- `LLAMA_ARG_CHAT_INPUT_SPECIAL` (as --chat-input-special): env form of --chat-input-special / --no-chat-input-special: whether special tokens written in chat message tex
- `LLAMA_CKPT_DEEP` (auto: on unless -sm tensor): drop the 4 + n_ubatch checkpoint (now only under -sm tensor)
- `LLAMA_CKPT_SKIP_RESTORED` (on): skip re-copying a just-restored checkpoint; no own checkpoint for a last user message near the prompt end
- `LLAMA_CKPT_USER_MIN_GAP` (64): skip re-copying a just-restored checkpoint; no own checkpoint for a last user message near the prompt end
- `LLAMA_GEN_PROMPT_BUDGET` (0 = off): prompt-token budget while another slot generates
- `LLAMA_STATE_DEFER` (on): state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy
- `LLAMA_STATE_MEMCPY_THREADS` (8): state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy
- `LLAMA_STATE_PINNED` (on): pinned staging buffer for host-side sequence state reads/writes; THP-aligned checkpoint vectors

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/server/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.


## Fast model switching: router prefetch (local patch 0204, 2026-12-21)

What it does: when the router is asked for a model that is not loaded, a background thread reads that model's files
(model, projector, draft) into the page cache while the previous model unloads and the new process starts. A model
that fell out of the page cache (with three models, the warm set holds two) then loads at page-cache speed instead of
disk speed. Works with the kv-plan cache (fit, 0203), which skips the probe contexts on a repeat load.

Is it firing: `router prefetch: reading N file(s) of <model> into the page cache while the previous model unloads`
and, when done, `router prefetch: <model>: N file(s), X GiB in the page cache after Y s`.

Switch: `LLAMA_ROUTER_PREFETCH` (default on, `0` = off). Linux only.
