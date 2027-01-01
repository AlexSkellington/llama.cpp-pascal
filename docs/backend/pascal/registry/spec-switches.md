# spec switches

From [spec.json](spec.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_ARG_SPEC_DRAFT_N_ADAPT` | CLI env alias | as --spec-draft-n-adapt | spec-policy | env form of --spec-draft-n-adapt: draft-mtp: choose the draft length of each round from the past rounds of the sequence, between with every draft token accepted,... | `common/arg.cpp:4363` | pascal | code (arg help) |
| `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_GOODPUT` | CLI env alias | as --spec-draft-n-adapt-goodput | spec-policy | env form of --spec-draft-n-adapt-goodput: adaptive draft length rule, implies --spec-draft-n-adapt: per sequence, the length with the most tokens per time, from the acceptance of each draft position and the measured round time | - | pascal | code (arg help) |
| `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_MIN` | CLI env alias | as --spec-draft-n-adapt-min | spec-policy | env form of --spec-draft-n-adapt-min: floor and start value of the adaptive draft length, see --spec-draft-n-adapt | `common/arg.cpp:4373` | pascal | code (arg help) |
| `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_STREAK` | CLI env alias | as --spec-draft-n-adapt-streak | spec-policy | env form of --spec-draft-n-adapt-streak: adaptive draft length rule, see --spec-draft-n-adapt: 0 = follow the running rate of fully accepted rounds, N = go up by... | `common/arg.cpp:4383` | pascal | code (arg help) |
| `LLAMA_ARG_SPEC_SELECT` | CLI env alias | as --spec-select | spec-policy | env form of --spec-select: with several --spec-type: per step, each sequence uses the draft with the most expected tokens per time (e.g. an n-gram draft of... | `common/arg.cpp:4521` | pascal | code (arg help) |
| `LLAMA_DRAFT_NMAX_LONG` | env | unset = off | spec-policy | context-dependent MTP draft length cap | `common/speculative.cpp:2161` | pascal | ledger |
| `LLAMA_DRAFT_NMAX_LONG_CTX` | env | 32768 | spec-policy | context-dependent MTP draft length cap | `common/speculative.cpp:2164` | pascal | ledger |
| `LLAMA_DRAFT_PIN` | env | off (=1 upstream pinned) | spec-model | with -sm tensor a separate draft is split over the target devices; fallback to one card | `common/speculative.cpp:3729` | pascal | ledger |
| `LLAMA_LP137` | env | 2 (0 off, 1 table only) | spec-execution | MTP draft chain on the devices (stage A: draft-vocab embedding table; stage B: chained steps sampled on device) | `common/speculative.cpp:33` | pascal | ledger |
| `LLAMA_LP155` | env | on | spec-model | DFlash/DSpark drafts gather target features from a row-bucketed view | `src/llama-graph.h:139` | pascal | ledger |
| `LLAMA_MTP_DRAFT_CTX_FIT` | env | on when LLAMA_MTP_DRAFT_KV_WINDOW > 0 (=0 off) | spec-model | LLAMA_MTP_DRAFT_CTX_FIT: size the draft context to the KV window | `common/pascal/fit/common-kv-plan.h:368`<br>`common/speculative.cpp:3854` | pascal | ledger |
| `LLAMA_MTP_DRAFT_KV_WINDOW` | env | unset = off (alias when the CLI value is -1) | spec-model | MTP draft KV window (keep last N positions per sequence in the draft context) | `common/pascal/fit/common-kv-plan.h:366`<br>`common/speculative.cpp:2253`<br>`common/speculative.cpp:3853` | pascal | ledger |
| `LLAMA_MTP_DRAFT_NO_PP` | env | off | spec-model | opt-in: no pipeline parallelism for the MTP draft context | `src/llama-context.cpp:193` | pascal | ledger |
| `LLAMA_MTP_DRAFT_VOCAB` | env | on (=0 full head) | spec-model | reduced-vocabulary MTP draft head: logits extraction + row split like output.weight + LLAMA_MTP_DRAFT_VOCAB opt-out | `src/models/qwen35.cpp:733`<br>`src/models/qwen35moe.cpp:797`<br>`src/models/qwen4exp.cpp:798` | pascal | ledger |
| `LLAMA_PASCAL_SPEC_EXECUTION` | env | auto (existing eligibility and switches) | spec-execution | Device draft table and chained MTP steps. The ordinary MTP path remains available. | `ggml/include/ggml-pascal-host-modes.h:76` | pascal | code |
| `LLAMA_PASCAL_SPEC_MODEL` | env | auto (existing eligibility and switches) | spec-model | Optional draft-only KV window setup and trimming. | `ggml/include/ggml-pascal-host-modes.h:68` | pascal | code |
| `LLAMA_PASCAL_SPEC_POLICY` | env | auto (existing eligibility and switches) | spec-policy | Adaptive speculative depth and backend selection. | `ggml/include/ggml-pascal-host-modes.h:84` | pascal | code |
| `LLAMA_SPEC_N_ADAPT` | env | default weights 0.10,0.88,0.92,0.94,0.60,0.72 | spec-policy | adaptive MTP draft length (--spec-draft-n-adapt) + LLAMA_SPEC_N_ADAPT tuning | `common/speculative.cpp:2937` | pascal | ledger |
| `LLAMA_SPEC_N_ADAPT_GP` | env | 0.85,0.03,0.40,0.70,0.05 | spec-policy | --spec-draft-n-adapt-goodput tuning: decay of the acceptance counts per round, hysteresis, prior cost of a draft token (x a round without draft), prior acceptance of position 1, weight of a new round time | `common/speculative.cpp:2242` | pascal | code |
| `LLAMA_SPEC_N_ADAPT_SELF` | env | 1 = on | spec-policy | enable self-calibrating draft cost, direct drift-scaled per-length timing, and concurrency-aware shared-batch timing in --spec-draft-n-adapt-goodput (0 = legacy) | `common/speculative.cpp:2237` | pascal | ledger |
| `LLAMA_SPEC_N_ADAPT_TRACE` | env | off | spec-policy | --spec-draft-n-adapt-goodput: one INFO line per verified draft (sequence, drafted, accepted, next length) | `common/speculative.cpp:2235` | pascal | code |
| `LLAMA_SPEC_SYNC_DFT` | env | on | spec-execution | a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces) | `tools/server/server-context.cpp:5459` | pascal | ledger |
| `LLAMA_SPEC_TEST_NODRAFT` | env | 0 (test hook) | spec-execution | a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces) | `tools/server/server-context.cpp:4476` | pascal | ledger |
