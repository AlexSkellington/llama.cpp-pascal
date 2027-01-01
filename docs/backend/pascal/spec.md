# spec: Speculative decoding: MTP chain, draft length, placement, sync

D5 category page (draft). Folder after the move: `ggml/src/ggml-cuda/pascal/spec/` for CUDA code, `src/pascal/spec/` for llama code, tests under `tests/pascal/spec/`.

## Fork-only files that move here

- `common/speculative-window.h`
- `common/pascal/spec/draft-n-goodput.h`

## Patches

From [registry/spec.json](registry/spec.json), written by `scripts/pascal/patches.py --update`.

| id | name | what it does | switch | probe | state |
|---|---|---|---|---|---|
| spec-model | Spec model | Draft model placement, vocabulary, context window and architecture-specific features. | `LLAMA_PASCAL_SPEC_MODEL`, `LLAMA_PASCAL_OFF=spec-model` | yes | default-on |
| spec-execution | Spec execution | GPU draft chaining, draft state reuse, synchronization and cache-only catch-up. | `LLAMA_PASCAL_SPEC_EXECUTION`, `LLAMA_PASCAL_OFF=spec-execution` | yes | default-on |
| spec-policy | Spec policy | Context-sensitive draft depth, adaptive goodput control, and n-gram/model selection. | `LLAMA_PASCAL_SPEC_POLICY`, `LLAMA_PASCAL_OFF=spec-policy` | yes | default-on |

Historical IDs and legacy probe aliases

- `spec-model` owns `0045`, `0058`, `0155`, `0160`, `0161`, `DRAFT-PIN`, `MTP-CTX-FIT`, `MTP-KV-WINDOW`, `UP-33767`
- `spec-execution` owns `0126`, `0137`, `0137b`, `0137c`, `0159`, `0200`, `MTP-OPT`, `UP-31750`
- `spec-policy` owns `0138`, `DRAFT-NMAX-LONG`, `SPEC-N-ADAPT`, `SPEC-SELECT`, `0231`

## Switches

See the [category switch table](registry/spec-switches.md).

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

## Subsystem modes

Unset or `auto` uses the existing switches and shape guards. `off` bypasses the grouped paths.

- `LLAMA_PASCAL_SPEC_MODEL` (`off`, `auto`). Optional draft-only KV window setup and trimming.
- `LLAMA_PASCAL_SPEC_EXECUTION` (`off`, `auto`). Device draft table and chained MTP steps. The ordinary MTP path remains available.
- `LLAMA_PASCAL_SPEC_POLICY` (`off`, `auto`). Adaptive speculative depth and backend selection.

The ordinary speculative path remains available in off mode. Existing draft-memory capacity checks still apply.
