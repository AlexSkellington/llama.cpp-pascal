# Test plan: adaptive MTP draft length, goodput rule (P5000, sm_61)

Branch: `claude/mtp-draft-n-goodput` (off `pascal` 7241a41c6). Run-only: build, set the paths, run the commands, send the result files to Alex. Nothing to edit or decide. If a step prints STOP, stop and report.

## Lab rules

- Never push to, merge into or deploy `pascal` (a push there reaches production in about 20 minutes).
- Don't read, edit or copy anything under `/etc/llamacpp`; use your own copy of the production Qwen4 child command line (`$ARGS_Q4`, as in the qwen-pascal-shapes plan, section 6).
- Never restart the production router (port 8081). Every GPU step runs inside `guard_window_ct201.py`.
- Test builds only, in their own directory. Install nothing into `/opt/llamacpp`.
- A change counts as a GAIN only above +1 % in both pairs of D A A D (the script applies this).
- Send results to Alex. Don't comment on GitHub, open PRs or merge anything.

## What is on the branch

| Change | Switch | Default |
|---|---|---|
| A third rule for the adaptive MTP draft length: per chat, the draft length with the most tokens per second. It keeps how often each draft position is accepted (given the ones before it) and times each round (one fitted line `a + b x length`, plus the extra time of a round with a rejected token). Bounds: `--spec-draft-n-adapt-min` .. `--spec-draft-n-max`. | `--spec-draft-n-adapt-goodput` (env `LLAMA_ARG_SPEC_DRAFT_N_ADAPT_GOODPUT=1`), tuning `LLAMA_SPEC_N_ADAPT_GP` | off: production is unchanged |

The existing rules stay as they are: `--spec-draft-n-adapt` alone is the accept-rate rule (Sam Davila, Dec 8-9), `--spec-draft-n-adapt-streak N` the streak rule. No CUDA file changes; the draft chain (0137) is launched for the chosen length as before, so no device sync is added.

## 1. Build (CT201)

```
cd /root/qps && rm -rf spec && mkdir spec && cd spec
# source: git archive of origin/claude/mtp-draft-n-goodput, unpacked here as ./br (record the sha)
cd br && cmake -B build-61 $CF && nice -n 19 cmake --build build-61 -j 8 --target llama-server test-draft-n-goodput
```

`$CF` is the flag set of the qwen-pascal-shapes plan, section 2. PASS: the build finishes. A compile error is a result: report its first lines and stop.

## 2. Unit test (CPU, no guard window)

```
./build-61/bin/test-draft-n-goodput
```

PASS: the last line is `all checks passed` (simulated rounds: prose, code and copied text, three draft costs, a change of text in the middle of a response: the length must be right within 12 rounds median, 20 at the 90th percentile).

## 3. Server runs (one guard window)

```
cd /root/qps/spec/br
export OUT=/root/qps/spec/results-$(date +%Y%m%d) SERVER_BIN=/root/qps/spec/br/build-61/bin SERVER_ARGS_FILE=$ARGS_Q4
PRODENV="..."   # every KEY=VALUE of the production child except LD_LIBRARY_PATH, as in the shapes plan section 11
python3 $G spec-adapt env PROD_ENV="$PRODENV" python3 scripts/pascal/spec-adapt-test.py
```

The script loads the server 10 times on port 8104 with production's arguments and environment, each time with its own draft length setting (the file's draft length flags are dropped): `nospec` (`--spec-type none`), `fixed2`..`fixed5` (`--spec-draft-n-max N`), then `rate`, `goodput`, `goodput`, `rate` (D A A D, both with min 2 and max 5). Each load answers the same 6 requests: prose, code and a copy-with-edit text, at temperature 0 and 1.0 (seed 1234), 384 tokens each, after one warm-up. The 10th load, `goodput_trace`, runs the goodput rule with `LLAMA_SPEC_N_ADAPT_TRACE=1` (one log line per verified draft: drafted length, accepted tokens, next length) on the three texts plus a mixed request (two paragraphs of prose, then a paragraph copied word for word) at temperature 0, and writes every draft's length to `spec_adapt_trace.csv`.

If the window is too short: `SPEC_CTX=65536` loads every arm with a 65536-token context (faster loads, same draft paths), and `SPEC_TEMPS=0` halves the requests. Say in the report if you used either.

## Pass rules (spec_adapt_verdict.csv)

- **a_identical** (temperature 0, per rule, load and text kind): PASS = the answer is identical to `nospec`. A difference is reported with the character where it starts and whether a fixed draft length also differs from `nospec` on that text (then the difference comes from the verify batch width, as in the shapes plan determinism step, not from the rule; still report it).
- **b_vs_best_fixed** (per text kind and temperature): PASS = the goodput rule's mean tok/s is at most 3 % below the best fixed draft length for that text kind. This is the main check: one setting that is about as fast as the best fixed length on every kind of text.
- **c_goodput_vs_rate** (per text kind and temperature): GAIN / NEUTRAL / REGRESSION of the goodput rule against the existing accept-rate rule, by the both-pairs rule.

- **d_dynamic** (goodput_trace, per text): shows that the length moves during a response. copy: PASS = the length reaches 4 or more within the first 20 drafts (CHECK = later or never: report it with the trace). prose, code: INFO with the number of drafts at each length and the number of length changes. mixed: INFO with the mean length of the first and second half of the response (expected higher in the second, copied half).

`spec_adapt_trace.csv` has one row per draft of the trace load (text, draft number, drafted length, accepted tokens, next length), so the length can be plotted against the draft number.

`spec_adapt.csv` has one row per load, text kind and temperature: tok/s, draft tokens, accepted tokens, acceptance, and `draft_lengths` (how many drafts of each length the chat used, from the server's `draft n:` line), so it shows whether the rule moved the length (for example mostly 2 on prose, mostly 4-5 on the copy text).

## Report to Alex

Branch sha, the build result, the unit test's output (it prints how many rounds the length takes to follow a change of text), `spec_adapt.csv`, `spec_adapt_trace.csv`, `spec_adapt_verdict.csv`, `run.log`. `$OUT/logs/` has every server log. Turning the rule on in production stays Alex's call.
