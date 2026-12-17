# Hardware qualification: branch claude/project-thread-e5srcm (issue 62)

Run-only. Nothing here asks the tester to change code, presets or production. The patch ledger is in
`pascal-patch-ledger.md` / `.json`.

## Lab rules

The lab rules of `CUDA-pascal-qwen-test-plan.md` apply unchanged: never push to, merge into or deploy `pascal`; never
restart the production router; every GPU step runs inside `guard_window_ct201.py`; test builds in their own
directories only; send results to Alex. Do not comment on GitHub or open a PR unless Alex asks.

## The four trees

| arm | sha | what it is | expected against B |
|---|---|---|---|
| B | `80516adfdf1cce0cd92f97907f4fa1b64457172b` | origin/pascal, baseline | - |
| C | `9d59bc189097a9436444a55349c9e23324629cff` | cleanup only (dead and duplicate code, one reader per switch, comments) | bit-identical everywhere |
| F | `f05e65f338bf2da420bc4c632536757254d02b06` | C + three fixes | bit-identical on every production shape (see "What the fixes change") |
| O | `30e8f5eb624223b5b52f4f0ce1808129852ba494` | F + staged-V eval cases + opt-in `GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE` | default: identical to F; with the switch: judged by KLD and speed |

`bc2e959b6ae733bbb39a1b52af3624094604693f` (tests only) sits between F and O, and the docs commit after O changes no
code; neither needs a build of its own.

### What the fixes change

- `ed09e4722` `GGML_CUDA_LP0071=0` with a q8_0 K and q4_0 V cache: B aborts in the DP4A decode launch, F falls back to the
  generic tile kernel. Production leaves LP0071 on, so nothing changes there.
- `bc1e74af9` DP4A prefill with more than about 1.07M KV rows at 8 KV heads (the int32 head stride of the K8T/V8T
  pre-pass overflows): B writes out of range, F takes the unstaged path. Below that size nothing changes.
- `f05e65f33` `LLAMA_MTP_DRAFT_CTX_FIT`: the draft context fit now follows the draft KV window when it is set on the
  command line, not only through `LLAMA_MTP_DRAFT_KV_WINDOW`. If production sets the window on the command line, the
  draft context in F is smaller than in B (compare the draft context's n_ctx in the load log). `LLAMA_MTP_DRAFT_CTX_FIT=0` restores B.

## 1. Record the setup

```
git fetch origin pascal claude/project-thread-e5srcm
git merge-base --is-ancestor 30e8f5eb624223b5b52f4f0ce1808129852ba494 origin/claude/project-thread-e5srcm || echo "STOP: sha missing"
for a in B:80516adfd C:9d59bc189 F:f05e65f33 O:30e8f5eb6; do
  git archive --format=tar --prefix=${a%%:*}/ ${a#*:} > /tmp/p62-${a%%:*}.tar; done
nvidia-smi -q | grep -E "Driver Version|Product Name|Clocks Throttle|Power Limit" > $OUT/setup.txt
<nvcc> --version >> $OUT/setup.txt
tr '\0' '\n' < /proc/<production child pid>/environ | grep -v '^LD_LIBRARY_PATH=' > $OUT/prod-env.txt
ps -o args= -p <production child pid> > $OUT/prod-args.txt
```

PASS: the sha check prints nothing, and `prod-env.txt` is not empty. Use `prod-env.txt` and `prod-args.txt` for every
server and identity arm, so all four trees run the production switches.

## 2. Build

Same flags as section 2 of `CUDA-pascal-qwen-test-plan.md` (sm 61, NCCL on, Release), one build directory per tree,
targets `llama-server test-backend-ops llama-bench llama-batched-bench llama-perplexity`.

PASS: all four build. A compile error is a result: report the first lines and stop. (Checked here with nvcc 12.6 for
sm_61, NCCL off: every changed file compiles with no new warning. The NCCL-only code paths were not compiled here.)

## 3. Ops (CUDA0 against the CPU)

For C, F and O:

```
for op in FLASH_ATTN_EXT MUL_MAT MUL_MAT_ID GATED_DELTA_NET SSM_CONV CONCAT PAD SET_ROWS NORM RMS_NORM ADD MUL; do
  $BIN/test-backend-ops test -b CUDA0 -o $op; done
```

O only, the new staged-V cases, default and with the opt-in:

```
$O/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=256,hsv=256,nh=1,.*kv=32768'
GGML_CUDA_PASCAL_STAGED_PREFILL_WIDE=1 $O/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT -p 'hsk=256,hsv=256,nh=1,.*kv=32768'
GGML_CUDA_LP0071=0 $O/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT
GGML_CUDA_LP0071=0 $B/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT     # record only: an abort here is the bug F fixes
GGML_CUDA_LP0027_TRACE=1 $C/test-backend-ops test -b CUDA0 -o FLASH_ATTN_EXT 2>&1 | grep -c -E 'LP_DP4A_PREFILL|LP0031_DP4A_DECODE'   # run on C and on B
```

PASS: exit code 0 and no FAIL line on every row for C, F and O. The 10 new cases take minutes on the CPU side; that is
expected. The trace line count on C must equal the count on B (the cleanup moved no case off the DP4A routes).

## 4. Identity (exact logits)

With the existing driver (`scripts/pascal-qwen-shapes-test.py identity`), base = B, branch = C, then base = B, branch =
F, then base = B, branch = O with no switch. Models Q4, Q36, Q38, ubatch 1, 2, 3, 4, 512, 2048, the production
environment from step 1.

PASS: every hash equals B's (or, in a group the driver marks non-deterministic, KLD within its rule). Any difference
between B and C is a bug in a cleanup commit: report the model and ubatch and stop.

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

## 6. Safety cases named in issue 62

- **#53 vision (Qwen3.6 with mmproj):** on C, F and O, send the watcher postcheck image prompt (the one that came back
  empty with PR #49) through `llama-server` with the production args. PASS: a non-empty answer that names the image
  content, in each of three runs, and the same text as B at temperature 0.
- **0170 deadlock:** on O, `-sm tensor` server with production args; 200 back-to-back short requests at `-np 2`, then
  `GGML_META_LP170=3` and the same 200. PASS: no hang (each request under 60 s), no `LP0199` timeout line, both GPUs idle
  within 5 s of the last answer.
- **0187/0188 allocations:** on O, with `LLAMA_LP0085_MAIN=1` added to the production environment (an A/B only; it is off
  in production), load at the production context and record the `decode slots reserved` and `compute buffer` lines,
  then 20 mixed short/long requests. PASS: the same slot count and buffer sizes as B under the same environment, no
  `realloc` or `failed to allocate` line, and RSS / VRAM flat after the first 5 requests. Without `LLAMA_LP0085_MAIN`
  the slots are off, which is the production state: report that the step was then not exercised.

## 7. Server smoke on the production set

O with `prod-args.txt` and `prod-env.txt`: MTP on and off, a 100k-token prompt then an edit-and-regenerate, a context
shift, a disk cache restore, two concurrent chats. PASS: no error line, MTP acceptance within 2 points of B, decode
tokens/s within 1 % of B (D A A D).

## 8. Report

Per step: PASS / FAIL / NOT RUN with the reason, raw logs, and the sha of each binary. If a family fails, say which
commit to drop: each sha in the table is a rollback point, and the cleanup commits come before the fixes and the opt-in.
