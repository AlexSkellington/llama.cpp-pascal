# Hardware qualification: Claude's commits on audit/pascal-62-sm61 (issue 62)

Run-only. Nothing here asks the tester to change code, presets or production. This plan covers the 13 commits Claude
added on top of Codex's tip `e3824d1cc`; Codex's own gates are in [README.md](README.md) and come first. The category
ledger is [consolidation.md](consolidation.md).

## Lab rules

The lab rules of `CUDA-pascal-qwen-test-plan.md` apply unchanged: never push to, merge into or deploy `pascal`; never
restart the production router; every GPU step runs inside `guard_window_ct201.py`; test builds in their own
directories only; send results to Alex. Do not comment on GitHub or open a PR unless Alex asks.

## The trees

| arm | sha | what it is | expected |
|---|---|---|---|
| B | `80516adfdf1cce0cd92f97907f4fa1b64457172b` | origin/pascal, baseline | - |
| X | `e3824d1cc` | Codex's tip (its README arm C plus the gate commits) | Codex's README |
| C | `d01ab4b2a` | X + Claude's cleanups (dead and duplicate code, one reader per switch, comments) | bit-identical to X everywhere |
| F | `f96062930` | C + two crash fixes | bit-identical to X on every production shape (see "What the fixes change") |
| O | `fbea50c53` | F + staged-V eval cases + opt-in `GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE` | default: identical to F; with the switch: judged by KLD and speed |
| N | `f4ad30574` | O + P6000 memory split (`7ad9043a4`) + opt-in fusions `GGML_CUDA_FUSE_STRIDED_GATE`, `GGML_CUDA_FUSE_VIEW_SUM` + chat.cpp build fix | default on two equal cards: identical to O; switches and mixed pairs: sections 5b and 6b |
| S | `a49604330` | N + cheaper lookups inside Codex's two Strata-derived opt-in kernels (`GGML_CUDA_PASCAL_PACK_PAIR`, `GGML_CUDA_PASCAL_IQ4_WIDE`) | default: identical to N; with either switch: identical to X with the same switch, faster or equal (section 5c) |

`002367861` (tests only) sits between F and O; the docs commit changes no code. Compare C, F, O and N against X, not B,
so that Codex's changes are not counted twice. One B vs N identity run (step 4) checks the whole branch.

### What the fixes change

- `560c2da5d` `GGML_CUDA_LP0071=0` with a q8_0 K and q4_0 V cache: X aborts in the DP4A decode launch, F falls back to the
  generic tile kernel. Production leaves LP0071 on, so nothing changes there.
- `f96062930` DP4A prefill with more than about 1.07M KV rows at 8 KV heads (the int32 head stride of the K8T/V8T
  pre-pass overflows): X writes out of range, F takes the unstaged path. Below that size nothing changes.
- The MTP draft window fix that Claude also had is Codex's `c8b5aea5c` here (part of X).

## 1. Record the setup

```
git fetch origin pascal audit/pascal-62-sm61
git merge-base --is-ancestor a49604330 origin/audit/pascal-62-sm61 || echo "STOP: sha missing"
for a in B:80516adfd X:e3824d1cc C:d01ab4b2a F:f96062930 O:fbea50c53 N:f4ad30574 S:a49604330; do
  git archive --format=tar --prefix=${a%%:*}/ ${a#*:} > /tmp/p62-${a%%:*}.tar; done
nvidia-smi -q | grep -E "Driver Version|Product Name|Clocks Throttle|Power Limit" > $OUT/setup.txt
<nvcc> --version >> $OUT/setup.txt
tr '\0' '\n' < /proc/<production child pid>/environ | grep -v '^LD_LIBRARY_PATH=' > $OUT/prod-env.txt
ps -o args= -p <production child pid> > $OUT/prod-args.txt
```

PASS: the sha check prints nothing, and `prod-env.txt` is not empty. Use `prod-env.txt` and `prod-args.txt` for every
server and identity arm, so all seven trees run the production switches.

## 2. Build

Same flags as section 2 of `CUDA-pascal-qwen-test-plan.md` (sm 61, NCCL on, Release), one build directory per tree,
targets `llama-server test-backend-ops llama-bench llama-batched-bench llama-perplexity`.

PASS: all seven build. A compile error is a result: report the first lines and stop. (Checked here with nvcc 12.6 for
sm_61, NCCL off: the whole tree builds with -DLLAMA_FATAL_WARNINGS=ON except six NCCL-only unused-function errors in ggml-cuda.cu that appear only with NCCL off. The NCCL code paths were not compiled here.)

## 3. Ops (CUDA0 against the CPU)

For X, C, F, O and N:

```
for op in FLASH_ATTN_EXT MUL_MAT MUL_MAT_ID GATED_DELTA_NET SSM_CONV CONCAT PAD SET_ROWS NORM RMS_NORM ADD MUL; do
  $BIN/test-backend-ops test -b CUDA0 -o $op; done
```

O only, the new staged-V cases, default and with the opt-in:

```
$O/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=256,hsv=256,nh=1,.*kv=32768'
GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE=1 $O/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=256,hsv=256,nh=1,.*kv=32768'
GGML_CUDA_LP0071=0 $O/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT
GGML_CUDA_LP0071=0 $X/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT     # record only: an abort here is the bug F fixes
GGML_CUDA_LP0027_TRACE=1 $C/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT 2>&1 | grep -c -E 'LP_DP4A_PREFILL|LP0031_DP4A_DECODE'   # run on C and on X
```

N only, the new fusion cases with each switch off and on:

```
for sw in "" GGML_CUDA_FUSE_STRIDED_GATE=1; do env $sw $N/test-backend-ops test -b CUDA0 -o CONT_SIGMOID_MUL,CONT_SILU_MUL,CONT_SOFTPLUS_MUL; done
for sw in "" GGML_CUDA_FUSE_VIEW_SUM=1;     do env $sw $N/test-backend-ops test -b CUDA0 -o VIEW_SUM; done
```

PASS: exit code 0 and no FAIL line on every row for C, F, O and N. The 10 new cases take minutes on the CPU side; that is
expected. The trace line count on C must equal the count on X (the cleanup moved no case off the DP4A routes).

## 4. Identity (exact logits)

With the existing driver (`scripts/pascal-qwen-shapes-test.py identity`), base = X, branch = C, then base = X, branch =
F, then base = X, branch = O with no switch, then base = B, branch = S with no switch (whole branch). Models Q4, Q36, Q38, ubatch 1, 2, 3, 4, 512, 2048, the production
environment from step 1.

PASS: every hash equals the base's (or, in a group the driver marks non-deterministic, KLD within its rule). Any difference
between X and C is a bug in a cleanup commit: report the model and ubatch and stop.

## 5. The opt-in candidate (O with GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE=1)

It sends prefill ubatches other than 1024 (at least 128 rows) and KV spans above 262144 through the staged Q8 / IQ4_NL
kernels. Production's `LLAMA_UB_RESERVE=256` and the adaptive ubatch make those shapes common at long context.

- Numerics: driver identity with KLD for Q4 and Q38 at ubatch 256, 512 and 1024. PASS: mean KLD at or below 2x the
  run-to-run KLD of O default, same top token at least 99.9 %.
- Speed: llama-bench prefill on Q4 and Q38 at depth 32768, 131072, 262144 and the largest that fits
  (`-d` with `-p 512 -ub 256,512,1024`), D A A D, O default (D) vs O with the switch (A). GAIN only if both pairs are at
  or above +1 %, REGRESSION if both are at or below -1 %.
- Memory: peak VRAM per GPU (nvidia-smi --query-gpu=memory.used every 200 ms) must not be higher with the switch by more
  than 64 MiB; the largest context that loads must be the same.

## 5b. The opt-in fusions (N with GGML_CUDA_FUSE_STRIDED_GATE=1 GGML_CUDA_FUSE_VIEW_SUM=1)

Both fused kernels compute the same float expressions in the same order as the kernels they replace, so the expected
result is bit-identical.

- Numerics: driver identity, base = N default, branch = N with both switches, Q4, Q36, Q38, ubatch 1, 4, 512, the
  production environment. PASS: every hash equal. A difference is a result: rerun with one switch at a time and report
  which one and which model.
- Speed: `llama-bench -p 0 -n 128` and `-p 512 -n 0` on Q4 and Q38, D A A D, N default (D) vs N with both switches (A).
  GAIN only if both pairs are at or above +1 %, REGRESSION if both are at or below -1 %. Then one switch at a time for
  any GAIN, so each can be judged alone.

## 5c. Codex's Strata-derived kernels, improved (X vs S, same switches)

Codex's two opt-in SM61 kernels are kept as they were, with Codex's MIT notice. Claude's `a49604330` only replaces how
they read the IQ4 table: the IQ4_XS wide conversion packs a lane's 8 nibbles into one word and looks them up with byte
permutes (12 -> 4 global loads per lane in sm_61 PTX), and the IQ4_NL pack pair reads one byte per V element and picks it
from the table in registers (PTX 2013 -> 1184 instructions, 105 -> 73 global loads). The int8 values and the float
expression are the same, so the output must be bit-identical to Codex's version. Checked here by CPU emulation of the
byte permutes over random words and by compiling for sm_61; nothing timed.

- Kernel harness, Codex's own, on each tree (it compares each kernel with the default kernel, then times ABBA):
  ```
  mkdir -p /tmp/p62-src && for t in X S; do tar -xf /tmp/p62-$t.tar -C /tmp/p62-src; done
  for t in X S; do (cd /tmp/p62-src/$t && python3 tests/pascal-62/check.py > $OUT/strata-$t.txt); done
  (cd /tmp/p62-src/S && python3 tests/pascal-62/check.py --check memcheck --limit 513)
  (cd /tmp/p62-src/S && python3 tests/pascal-62/check.py --check racecheck --limit 1025)
  ```
  PASS: every row of S says `exact`, and both
  sanitizer runs exit 0. Speed: for each row, the ratio candidate/default (mean of the candidate columns, positions 2, 3, 5 and 8, over
  the mean of the default columns, positions 1, 4, 6 and 7) on S against the same ratio on X. GAIN for a kernel if S is at least 3 % lower on both P5000 cards in the 3
  largest rows; REGRESSION if at least 3 % higher. Run it on a P6000 too if one is in the lab (GP102, 30 SMs).
- End to end: driver identity, base = X with `GGML_CUDA_PASCAL_PACK_PAIR=1 GGML_CUDA_PASCAL_IQ4_WIDE=1`, branch = S with
  the same two switches, Q4 (IQ4_NL K and V pool) at ubatch 1, 512, 2048, the production environment. PASS: every hash
  equal. Then `llama-bench -p 512 -n 0 -d 32768,131072` D A A D, X with both switches (D) vs S with both switches (A),
  same GAIN / REGRESSION rule as section 5.
- If S is not faster, keep Codex's version: drop only `a49604330`; it touches nothing else.

## 6. Safety cases named in issue 62

- **#53 vision (Qwen3.6 with mmproj):** on C, F, O and N, send the watcher postcheck image prompt (the one that came back
  empty with PR #49) through `llama-server` with the production args. PASS: a non-empty answer that names the image
  content, in each of three runs, and the same text as X at temperature 0.
- **0170 deadlock:** on N, `-sm tensor` server with production args; 200 back-to-back short requests at `-np 2`, then
  `GGML_META_LP170=3` and the same 200. PASS: no hang (each request under 60 s), no `LP0199` timeout line, both GPUs idle
  within 5 s of the last answer.
- **0187/0188 allocations:** on N, with `LLAMA_LP0085_MAIN=1` added to the production environment (an A/B only; it is off
  in production), load at the production context and record the `decode slots reserved` and `compute buffer` lines,
  then 20 mixed short/long requests. PASS: the same slot count and buffer sizes as X under the same environment, no
  `realloc` or `failed to allocate` line, and RSS / VRAM flat after the first 5 requests. Without `LLAMA_LP0085_MAIN`
  the slots are off, which is the production state: report that the step was then not exercised.

## 6b. P6000 (GP102: sm_61, 30 SMs, 24 GiB, 3 MiB L2)

Run with whatever P6000s the lab has; mark a case NOT RUN if its cards are missing. Builds are the same sm_61 binaries.

1. **Single P6000 and P6000 pair, tree N:** steps 3 and 4 with base = X and branch = N on the same cards (hashes are
   compared on the same cards only; a P6000 may pick other split-k counts than a P5000). PASS as in steps 3 and 4.
2. **Mixed P5000 + P6000, `-sm tensor`, no `-ts`:** load Q38 with the production args on N, then on N with
   `LLAMA_SPLIT_TENSOR_AUTO=0`, then on X. PASS: N prints `GPUs of unequal memory, -sm tensor splits by total memory`,
   the other two do not; peak VRAM (nvidia-smi every 200 ms) on the P6000 is at least 1.3x the P5000's on N and about
   equal on the other two; the largest `-c` that loads on N is at least the one on X; driver identity N vs
   `LLAMA_SPLIT_TENSOR_AUTO=0` within the KLD rule of step 5 (a new split changes reduction order, so not bit-identical).
   Record decode and prefill speed for both (D A A D), informational.
3. **Mixed pair with `-ts 16,24` and `-ts 1,1`:** N prints no auto-split line and matches X with the same `-ts`. PASS:
   identity hashes equal to X.
4. **Mixed pair, `-sm layer`:** record the `kv-plan` lines on X and N. PASS: identical lines (the plan already takes the
   smaller card), and no `failed to allocate`.
5. **Tuned tables on P6000** (they were measured on P5000): decode D A A D on a single P6000 for each switch off vs
   default: `GGML_CUDA_KT_MMVQ=0`, `GGML_CUDA_MMQ_ROW_INNERMOST=0`, and prefill with `GGML_CUDA_PF_DENSE_RPB` at the values
   the existing plan sweeps. Report only; a switch that wins on P6000 and loses on P5000 means a per-device entry is
   needed, which comes back as a code change.
6. **Long context at 24 GiB:** on a P6000 pair, the largest `-c` that loads with the production args, then a prompt that
   fills it. PASS: no error line, no NaN, and above about 1.07M KV rows at 8 KV heads the `LP0027_TRACE` shows the
   unstaged route (the f96062930 guard), not a crash.

## 7. Server smoke on the production set

S with `prod-args.txt` and `prod-env.txt`: MTP on and off, a 100k-token prompt then an edit-and-regenerate, a context
shift, a disk cache restore, two concurrent chats. PASS: no error line, MTP acceptance within 2 points of X, decode
tokens/s within 1 % of X (D A A D).

## 8. Report

Per step: PASS / FAIL / NOT RUN with the reason, raw logs, and the sha of each binary. If a family fails, say which
commit to drop: each sha in the table is a rollback point, and the cleanup commits come before the fixes and the opt-ins.
