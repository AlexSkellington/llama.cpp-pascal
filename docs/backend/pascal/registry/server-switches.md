# server switches

From [server.json](server.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_ARG_CACHE_DISK_IDLE` | CLI env alias | as --cache-disk-idle | server-cache | env form of --cache-disk-idle: save slot states to the on-disk prompt cache after this many idle seconds | `common/arg.cpp:1790` | pascal | code (arg help) |
| `LLAMA_ARG_CACHE_DISK_MIB` | CLI env alias | as --cache-disk-mib | server-cache | env form of --cache-disk-mib: size budget in MiB of the whole on-disk prompt cache directory, shared by every model; least recently used files (of any model) are... | `common/arg.cpp:1783` | pascal | code (arg help) |
| `LLAMA_ARG_CACHE_DISK_MIN_TOKENS` | CLI env alias | as --cache-disk-min-tokens | server-cache | env form of --cache-disk-min-tokens: prompts shorter than this are neither saved to nor looked up in the on-disk prompt cache | `common/arg.cpp:1797` | pascal | code (arg help) |
| `LLAMA_ARG_CACHE_DISK_PATH` | CLI env alias | as --cache-disk-path | server-cache | env form of --cache-disk-path: directory for the on-disk prompt cache (one subdirectory per model file): slot states are saved when the server is idle and on... | `common/arg.cpp:1775` | pascal | code (arg help) |
| `LLAMA_ARG_CHAT_INPUT_SPECIAL` | CLI env alias | as --chat-input-special | server-requests | env form of --chat-input-special / --no-chat-input-special: whether special tokens written in chat message text (user, tool, system and assistant history) are... | `common/arg.cpp:3982` | pascal | code (arg help) |
| `LLAMA_CKPT_DEEP` | env | auto: on unless -sm tensor | server-cache | drop the 4 + n_ubatch checkpoint (now only under -sm tensor) | `tools/server/server-context.cpp:5195` | pascal | ledger |
| `LLAMA_CKPT_SKIP_RESTORED` | env | on | server-cache | skip re-copying a just-restored checkpoint; no own checkpoint for a last user message near the prompt end | `tools/server/server-context.cpp:3238` | pascal | ledger |
| `LLAMA_CKPT_USER_MIN_GAP` | env | 64 | server-cache | skip re-copying a just-restored checkpoint; no own checkpoint for a last user message near the prompt end | `tools/server/server-context.cpp:5177` | pascal | ledger |
| `LLAMA_GEN_PROMPT_BUDGET` | env | 0 = off | server-requests | prompt-token budget while another slot generates | `tools/server/server-context.cpp:4607` | pascal | ledger |
| `LLAMA_PASCAL_SERVER_CACHE` | env | auto (existing eligibility and switches) | server-cache | Server disk prompt cache. The in-memory prompt cache remains available. | `ggml/include/ggml-pascal-host-modes.h:92` | pascal | code |
| `LLAMA_PASCAL_SERVER_REQUESTS` | env | auto (existing eligibility and switches) | server-requests | Post-speculation warmup and prompt budget while another slot generates. | `ggml/include/ggml-pascal-host-modes.h:100` | pascal | code |
| `LLAMA_SERVER_POST_SPEC_WARMUP` | env | 1 = on | server-requests | defer llama-server warmup until after common_speculative_init() and warm target prefill/decode/verify + draft context | `tools/server/pascal/server/server-post-spec-warmup.h:17` | pascal | ledger |
| `LLAMA_STATE_DEFER` | env | on | server-cache | state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy | `src/llama-context.cpp:4908` | pascal | ledger |
| `LLAMA_STATE_MEMCPY_THREADS` | env | 8 | server-cache | state copies: one stream sync per device (deferred CUDA syncs) + threaded stage memcpy | `src/llama-context.cpp:4939` | pascal | ledger |
| `LLAMA_STATE_PINNED` | env | on | server-cache | pinned staging buffer for host-side sequence state reads/writes; THP-aligned checkpoint vectors | `src/llama-context.cpp:4827` | pascal | ledger |
