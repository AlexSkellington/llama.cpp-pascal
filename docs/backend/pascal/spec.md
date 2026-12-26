# spec: Speculative decoding: MTP chain, draft length, placement, sync

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/spec/` for CUDA code, `src/pascal/spec/` for llama code, tests under `tests/pascal/spec/`.

## Fork-only files that move here

- `common/speculative-window.h`
- `common/pascal/spec/draft-n-goodput.h`

## Patches

From [patches.json](patches.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| 0045 | small-vocabulary-draft-head | reduced-vocabulary MTP draft head: logits extraction + row split like output.weight + LLAMA_MTP_DRAFT_VOCAB opt-out | `LLAMA_MTP_DRAFT_VOCAB`, `LLAMA_PASCAL_OFF=0045` | yes | default-on |
| 0058 |  | remember logits rows already holding the -inf draft pattern (no refill per step) | - | - | part of 0045 |
| 0126 | one-sync-per-draft-batch | one synchronize for the MTP nextn rows of a prompt batch (nosync getter) | `LLAMA_PASCAL_OFF=0126` | yes | default-on |
| 0137 | gpu-draft-chain | MTP draft chain on the devices (stage A: draft-vocab embedding table; stage B: chained steps sampled on device) | `LLAMA_LP137`, `LLAMA_MTP_STEP_TIMING`, `LLAMA_PASCAL_OFF=0137` | yes | default-on |
| 0137b | gpu-draft-state | stage B on-device pick/feed/results state (lp137b) + opt-in pick/sample/results optimisations | `LLAMA_MTP_OPT_PICK_FUSED`, `LLAMA_MTP_OPT_RESULTS_ASYNC`, `LLAMA_MTP_OPT_SAMPLE_CACHE` | - | part of 0137 |
| 0137c |  | model side: a chained draft step reads its token row + hidden state from device tensors | - | - | part of 0137 |
| 0138 | shorter-drafts-at-long-context | context-dependent MTP draft length cap | `LLAMA_DRAFT_NMAX_LONG`, `LLAMA_DRAFT_NMAX_LONG_CTX`, `LLAMA_PASCAL_ON=0138` | yes | opt-in |
| 0155 | draft-features-from-buckets | DFlash/DSpark drafts gather target features from a row-bucketed view | `LLAMA_LP155`, `LLAMA_PASCAL_OFF=0155` | yes | default-on |
| 0159 |  | 0137 for qwen4exp: draft-vocab rows + n_embd_out-wide hidden state on the devices | - | - | part of 0137 |
| 0160 | split-separate-draft | with -sm tensor a separate draft is split over the target devices; fallback to one card | `LLAMA_DRAFT_PIN`, `LLAMA_PASCAL_OFF=0160` | yes | default-on |
| 0161 |  | stage B only on a tensor-split draft (refuse a single-device draft before any chained decode) | - | - | part of 0137 |
| 0200 | wait-for-draft-catch-up | a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces) | `LLAMA_SPEC_SYNC_DFT`, `LLAMA_SPEC_TEST_NODRAFT`, `LLAMA_PASCAL_OFF=0200` | yes | default-on |
| DRAFT-NMAX-LONG |  | LLAMA_DRAFT_NMAX_LONG / _CTX | - | - | part of 0138 |
| DRAFT-PIN |  | LLAMA_DRAFT_PIN=1 keeps upstream's pinned single-device draft | `LLAMA_DRAFT_PIN` | - | part of 0160 |
| MTP-CTX-FIT | draft-context-fits-window | LLAMA_MTP_DRAFT_CTX_FIT: size the draft context to the KV window | `LLAMA_MTP_DRAFT_CTX_FIT`, `LLAMA_PASCAL_OFF=MTP-CTX-FIT` | yes | default-on |
| MTP-KV-WINDOW | draft-context-window | MTP draft KV window (keep last N positions per sequence in the draft context) | `LLAMA_MTP_DRAFT_KV_WINDOW`, `LLAMA_PASCAL_ON=MTP-KV-WINDOW` | yes | opt-in |
| MTP-OPT | draft-chain-experiments | LLAMA_MTP_OPT_* experiments + LLAMA_MTP_FOLD_MAX + LLAMA_MTP_STEP_TIMING | `LLAMA_MTP_FOLD_MAX`, `LLAMA_MTP_OPT_FOLD_CATCHUP`, `LLAMA_MTP_OPT_INPUT_SYNC`, `LLAMA_MTP_OPT_PICK_FUSED`, `LLAMA_MTP_OPT_RESULTS_ASYNC`, `LLAMA_MTP_OPT_SAMPLE_CACHE`, `LLAMA_MTP_STEP_TIMING` | - | part of 0137 |
| SPEC-N-ADAPT | adaptive-draft-length | Adaptive MTP draft length (--spec-draft-n-adapt): longer drafts while they are accepted, shorter ones when they are not. When several chats draft at once, all use the base length. | `--spec-draft-n-adapt`, `LLAMA_SPEC_N_ADAPT`, `LLAMA_SPEC_N_ADAPT_GP`, `LLAMA_SPEC_N_ADAPT_TRACE`, `LLAMA_PASCAL_OFF=SPEC-N-ADAPT` | yes | opt-in |
| SPEC-SELECT | choose-ngram-or-model-draft | --spec-select: per-step choice between n-gram and model drafts | `--spec-select`, `LLAMA_PASCAL_OFF=SPEC-SELECT` | yes | opt-in |
| UP-31750 | cache-only-draft-catch-up | KV-only MTP catch-up including Qwen4 sparse index updates (build_attn_kv_store) | `LLAMA_PASCAL_OFF=UP-31750` | yes | default-on |
| UP-33767 | no-draft-pipeline-parallelism | opt-in: no pipeline parallelism for the MTP draft context | `LLAMA_MTP_DRAFT_NO_PP`, `LLAMA_PASCAL_ON=UP-33767` | yes | opt-in |
| 0231 | spec-goodput-self-calibrate | Self-calibrating, concurrency-aware goodput draft-length controller (--spec-draft-n-adapt-goodput): replaces the hardcoded 0.40 draft-cost prior with live measured draft_us ratio + verify margin, stores direct drift-scaled per-length round times t_len[L] to capture non-linear MMVQ->MMQ cliffs without context-depth staleness, adds self-scaled switch-cost prior + warm reset() + step-by-1 unmeasured exploration guard to cut CUDA-graph recapture thrashing by 68-92%, and adds per-concurrency shared-batch timing buckets for multi-chat. Validated on 2x GP102 and 2x GP104 across Qwen3.6/3.8/4 (+3.0% to +15.6% 1-chat, up to +18.5% 4-chat, 3/3 vision PASS). | `LLAMA_SPEC_N_ADAPT_SELF`, `LLAMA_PASCAL_OFF=0231`, `LLAMA_PASCAL_OFF=0231` | yes | default-on |
| 0240 | mtp-skip-old-prompt | Alex_C_T: prompt text before the part the MTP draft reads costs nothing extra. Those ubatches run like without drafting (no hidden rows, the last layer stops at its cache write), and the server does not wait for them. The draft still reads the end of the prompt, so its proposals and the output do not change. | `LLAMA_PASCAL_OFF=0240` | yes | default-on |
| 0241 | mtp-read-behind | Alex_C_T: while the target reads a prompt, the MTP draft reads the rows of one ubatch as soon as the next ubatch is queued, inside the target decode. Before, the server waited after every prompt batch until the target was done, let the draft read, and only then prepared the next batch, with idle devices. Same tokens and hidden rows for the draft. Only for prompt ubatches of at least 64 text tokens without outputs, whose draft graphs hold no all-reduce (see 0200). | `LLAMA_PASCAL_OFF=0241` | yes | default-on |
| 0247 | mtp-read-in-queue-order | Alex_C_T: while a prompt is read, the draft waits for the target rows on the devices, not on the host, and the last row stays on the device for the next ubatch. A restore point takes it from there in the background (0245). Before, the host stood still at every restore point until the target was done, although the draft part of it is a few bytes. A target ubatch waits only for reads of the rows that it overwrites. | `LLAMA_PASCAL_OFF=0247` | yes | default-on |

## Switches

Full rows in [switches.md](switches.md#spec).

- `LLAMA_ARG_SPEC_DRAFT_N_ADAPT` (as --spec-draft-n-adapt): env form of --spec-draft-n-adapt: draft-mtp: choose the draft length of each round from the past rounds of the
- `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_GOODPUT` (as --spec-draft-n-adapt-goodput): env form of --spec-draft-n-adapt-goodput: the goodput rule of the adaptive draft length, see below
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
- `LLAMA_SPEC_N_ADAPT_GP` (0.85,0.03,0.40,0.70,0.05): --spec-draft-n-adapt-goodput tuning: count decay, hysteresis, prior draft token cost, prior acceptance, round time weight
- `LLAMA_SPEC_N_ADAPT_TRACE` (off): --spec-draft-n-adapt-goodput: one INFO line per verified draft (`goodput trace: seq S drafted L accepted A next N`)
- `LLAMA_SPEC_SYNC_DFT` (on): a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces)
- `LLAMA_SPEC_TEST_NODRAFT` (0 (test hook)): a step without a draft waits for the draft context's catch-up decode (no overlapping all-reduces)

## Adaptive draft length

`--spec-draft-n-adapt` moves the MTP draft length of each sequence between `--spec-draft-n-adapt-min` and `--spec-draft-n-max` (for MTP2 to MTP5: `--spec-draft-n-adapt --spec-draft-n-adapt-min 2 --spec-draft-n-max 5`). It has three rules:

The first rounds of a fresh server are slow (236 ms instead of 18 on 2x P5000). A round that is much faster than the learned times
therefore replaces them, otherwise every length looks equally fast and prose keeps the long drafts of an easy first answer.

The defaults suit models whose draft tokens cost about 40 % of a round. Where they are cheaper (19 % on a dense 27B and a 35B MoE model),
`LLAMA_SPEC_N_ADAPT_GP="0.85,0.08,0.20"` finds the long drafts sooner: code +17 %, reasoning +17 %, edits +15 % on the MoE model with
2 to 6 tokens, prose unchanged. On a model with dearer draft tokens the same values cost 12 % on code.

With several chats drafting at the same time every chat uses the base length: the round times are measured with one chat, and
several chats share a batch. On 2x P5000 with four chats this gives +33 to +38 % on a dense 27B model (3 to 5 tokens).

- accept-rate (default): a running rate of rounds with every draft token accepted, one step up or down at fixed thresholds (tuned on 2x P5000, Qwen4).
- streak (`--spec-draft-n-adapt-streak N`): one step up after N fully accepted rounds in a row, down to one more than the accepted tokens after a miss.
- goodput (`--spec-draft-n-adapt-goodput`, implies `--spec-draft-n-adapt`): the length with the most tokens per time. It keeps, per sequence, the acceptance of each draft position given the earlier ones (decayed counts, each position estimated with the one before it as prior), and fits the round time `a + b x length` to timed rounds (a round is timed from its draft to the next draft of the same sequence, only when it is the only drafting sequence and its verify batch holds only its draft). A rejected token adds a separately learned replay time. The length is chosen again after every verified draft and changes when the best one wins by 3 %. The counts decay by 0.85 per round, so a change of text moves the length within about 10 rounds (simulated: prose to copied text 9 rounds median, copied text to prose 4). Until rounds are timed, a draft token costs 0.40 of a round without draft (the 2x P5000 Qwen4 value). Code: `common/pascal/spec/draft-n-goodput.h`; test: `tests/pascal/spec/test-draft-n-goodput.cpp` (simulated text kinds and draft costs).

The draft length choice runs on the host from the verified rounds; the on-device draft chain (0137) is launched for the chosen length, so no rule adds a device sync. With several sequences drafting at once, the goodput rule keeps its acceptance per sequence but learns round times only from rounds with one drafting sequence.

## Status

- Layout: D5 moves under way: fork-only blocks of 40+ lines now sit in `pascal/spec/` folders (each is included at its old position, moved verbatim); smaller hooks stay in the upstream files.
