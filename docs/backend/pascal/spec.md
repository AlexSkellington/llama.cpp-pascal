# spec: Speculative decoding: MTP chain, draft length, placement, sync

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/spec/` for CUDA code, `src/pascal/spec/` for llama code, tests under `tests/pascal/spec/`.

## Fork-only files that move here

- `common/speculative-window.h`

## Patches

From the ledger ([consolidation.md](../pascal-62/consolidation.md)).

| id | title | live | disposition |
|---|---|---|---|
| 0045 | reduced-vocabulary MTP draft head: logits extraction + row split like output.weight + LLAMA_MTP_DRAFT_VOCAB opt-out | default-on | KEEP |
| 0058 | remember logits rows already holding the -inf draft pattern (no refill per step) | default-on | MERGE INTO 0045 |
| 0126 | one synchronize for the MTP nextn rows of a prompt batch (nosync getter) | default-on | KEEP |
| 0137 | MTP draft chain on the devices (stage A: draft-vocab embedding table; stage B: chained steps sampled on device) | default-on | KEEP |
| 0137b | stage B on-device pick/feed/results state (lp137b) + opt-in pick/sample/results optimisations | default-on | KEEP |
| 0137c | model side: a chained draft step reads its token row + hidden state from device tensors | default-on | MERGE INTO 0137 |
| 0138 | context-dependent MTP draft length cap | opt-in | KEEP |
| 0155 | DFlash/DSpark drafts gather target features from a row-bucketed view | default-on | KEEP |
| 0159 | 0137 for qwen4exp: draft-vocab rows + n_embd_out-wide hidden state on the devices | default-on | MERGE INTO 0137 |
| 0160 | with -sm tensor a separate draft is split over the target devices; fallback to one card | default-on | KEEP |
| 0161 | stage B only on a tensor-split draft (refuse a single-device draft before any chained decode) | default-on | MERGE INTO 0137 |
| 0200 | a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces) | default-on | KEEP |
| DRAFT-NMAX-LONG | LLAMA_DRAFT_NMAX_LONG / _CTX | opt-in | MERGE INTO 0138 |
| DRAFT-PIN | LLAMA_DRAFT_PIN=1 keeps upstream's pinned single-device draft | opt-in | MERGE INTO 0160 |
| MTP-CTX-FIT | LLAMA_MTP_DRAFT_CTX_FIT: size the draft context to the KV window | opt-in | KEEP |
| MTP-KV-WINDOW | MTP draft KV window (keep last N positions per sequence in the draft context) | opt-in | KEEP |
| MTP-OPT | LLAMA_MTP_OPT_* experiments + LLAMA_MTP_FOLD_MAX + LLAMA_MTP_STEP_TIMING | opt-in | NEEDS HARDWARE |
| SPEC-N-ADAPT | adaptive MTP draft length (--spec-draft-n-adapt) + LLAMA_SPEC_N_ADAPT tuning | opt-in | KEEP |
| SPEC-SELECT | --spec-select: per-step choice between n-gram and model drafts | opt-in | KEEP |
| UP-31750 | KV-only graphs for MTP draft catch-up (build_attn_kv_store) | default-on | KEEP |
| UP-33767 | opt-in: no pipeline parallelism for the MTP draft context | opt-in | NEEDS HARDWARE |

## Switches

Full rows in [switches.md](switches.md#spec).

- `LLAMA_ARG_SPEC_DRAFT_N_ADAPT` (as --spec-draft-n-adapt): env form of --spec-draft-n-adapt: draft-mtp: choose the draft length of each round from the past rounds of the
- `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_MIN` (as --spec-draft-n-adapt-min): env form of --spec-draft-n-adapt-min: floor and start value of the adaptive draft length, see --spec-draft-n-a
- `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_STREAK` (as --spec-draft-n-adapt-streak): env form of --spec-draft-n-adapt-streak: adaptive draft length rule, see --spec-draft-n-adapt: 0 = follow the 
- `LLAMA_ARG_SPEC_SELECT` (as --spec-select): env form of --spec-select: with several --spec-type: per step, each sequence uses the draft with the most expe
- `LLAMA_DRAFT_NMAX_LONG` (unset = off): context-dependent MTP draft length cap
- `LLAMA_DRAFT_NMAX_LONG_CTX` (32768): context-dependent MTP draft length cap
- `LLAMA_DRAFT_PIN` (off (=1 upstream pinned)): with -sm tensor a separate draft is split over the target devices; fallback to one card
- `LLAMA_LP137` (2 (0 off, 1 table only)): MTP draft chain on the devices (stage A: draft-vocab embedding table; stage B: chained steps sampled on device
- `LLAMA_LP155` (on): DFlash/DSpark drafts gather target features from a row-bucketed view
- `LLAMA_MTP_DRAFT_CTX_FIT` (on when LLAMA_MTP_DRAFT_KV_WINDOW > 0 (=0 off)): LLAMA_MTP_DRAFT_CTX_FIT: size the draft context to the KV window
- `LLAMA_MTP_DRAFT_KV_WINDOW` (unset = off (alias when the CLI value is -1)): MTP draft KV window (keep last N positions per sequence in the draft context)
- `LLAMA_MTP_DRAFT_NO_PP` (off): opt-in: no pipeline parallelism for the MTP draft context
- `LLAMA_MTP_DRAFT_VOCAB` (on (=0 full head)): reduced-vocabulary MTP draft head: logits extraction + row split like output.weight + LLAMA_MTP_DRAFT_VOCAB op
- `LLAMA_MTP_FOLD_MAX` (3): LLAMA_MTP_OPT_* experiments + LLAMA_MTP_FOLD_MAX + LLAMA_MTP_STEP_TIMING
- `LLAMA_MTP_OPT_FOLD_CATCHUP` (off): LLAMA_MTP_OPT_* experiments + LLAMA_MTP_FOLD_MAX + LLAMA_MTP_STEP_TIMING
- `LLAMA_MTP_OPT_INPUT_SYNC` (off): LLAMA_MTP_OPT_* experiments + LLAMA_MTP_FOLD_MAX + LLAMA_MTP_STEP_TIMING
- `LLAMA_MTP_OPT_PICK_FUSED` (off): stage B on-device pick/feed/results state (lp137b) + opt-in pick/sample/results optimisations
- `LLAMA_MTP_OPT_RESULTS_ASYNC` (off): stage B on-device pick/feed/results state (lp137b) + opt-in pick/sample/results optimisations
- `LLAMA_MTP_OPT_SAMPLE_CACHE` (off): stage B on-device pick/feed/results state (lp137b) + opt-in pick/sample/results optimisations
- `LLAMA_SPEC_N_ADAPT` (default weights 0.10,0.88,0.92,0.94,0.60,0.72): adaptive MTP draft length (--spec-draft-n-adapt) + LLAMA_SPEC_N_ADAPT tuning
- `LLAMA_SPEC_SYNC_DFT` (on): a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces)
- `LLAMA_SPEC_TEST_NODRAFT` (0 (test hook)): a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces)

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/spec/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.
