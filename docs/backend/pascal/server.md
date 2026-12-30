# server: Server: batching, prompt cache, checkpoints, disk cache

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/server/` for CUDA code, `src/pascal/server/` for llama code, tests under `tests/pascal/server/`.

## Fork-only files that move here

- `tests/test-chat-tool-injection.cpp`

## Patches

From [registry/server.json](registry/server.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| server-cache | Server cache | Disk and prompt caches, checkpoint scheduling and state-copy optimization. | `LLAMA_PASCAL_SERVER_CACHE`, `LLAMA_PASCAL_OFF=server-cache` | yes | default-on |
| server-requests | Server requests | Prompt batching, input token policy, slot recovery and speculative warm-up. | `LLAMA_PASCAL_SERVER_REQUESTS`, `LLAMA_PASCAL_OFF=server-requests` | yes | default-on |

Historical IDs and legacy probe aliases

- `server-cache` owns `0059`, `0092`, `0093`, `0121`, `0124`, `STATE-CKPT-FLAGS`
- `server-requests` owns `0136`, `0230`, `NO-CHAT-INPUT-SPECIAL`, `UP-33777`

## Switches

See the [category switch table](registry/server-switches.md).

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

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `LLAMA_PASCAL_SERVER_CACHE` (`off`, `auto`). Server disk prompt cache. The in-memory prompt cache remains available.
- `LLAMA_PASCAL_SERVER_REQUESTS` (`off`, `auto`). Post-speculation warmup and prompt budget while another slot generates.

Ordinary request processing and in-memory prompt reuse are available in both modes.
