# Hardware qualification: Claude's commits on audit/pascal-62-sm61 (issue 62)

Run-only, for Codex, which drives GPU testing from 2026-12-18 (Alex's call; nothing here is for Qwen any more). Nothing
here asks you to change code, presets or production. This plan covers the commits Claude added on top of Codex's tip
`e3824d1cc`; Codex's own gates are in [README.md](README.md) and come first. The category ledger is
[consolidation.md](consolidation.md).

**Before anything else: please delete `claude/project-thread-e5srcm`** (`git push origin --delete
claude/project-thread-e5srcm`). Alex asked for it; it is superseded by this branch and deleting it closes draft PR #64.
Claude's session was refused by the git proxy.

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
| U | `2039e2dc2` | S + dispatch trace (`GGML_CUDA_DISPATCH_TRACE`) + PLE table registered in place (`LLAMA_PLE_UVA`) | trace unset: identical to S; PLE UVA: section 9 |
| V | `921f97079` | U + `LLAMA_UB_SPEED_TABLE` (fastest ubatch per context length) | env unset: identical to U; with a table: section 10 |
| P | `e2522d468` | V + packed warp sums in mul_mat_vec_q (default) and, build opt-in, in FA vec | identical to V on every shape (section 11) |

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
git merge-base --is-ancestor e2522d468 origin/audit/pascal-62-sm61 || echo "STOP: sha missing"
for a in B:80516adfd X:e3824d1cc C:d01ab4b2a F:f96062930 O:fbea50c53 N:f4ad30574 S:a49604330 U:2039e2dc2 V:921f97079 P:e2522d468; do
  git archive --format=tar --prefix=${a%%:*}/ ${a#*:} > /tmp/p62-${a%%:*}.tar; done
nvidia-smi -q | grep -E "Driver Version|Product Name|Clocks Throttle|Power Limit" > $OUT/setup.txt
<nvcc> --version >> $OUT/setup.txt
tr '\0' '\n' < /proc/<production child pid>/environ | grep -v '^LD_LIBRARY_PATH=' > $OUT/prod-env.txt
ps -o args= -p <production child pid> > $OUT/prod-args.txt
```

PASS: the sha check prints nothing, and `prod-env.txt` is not empty. Use `prod-env.txt` and `prod-args.txt` for every
server and identity arm, so every tree runs the production switches.

## 2. Build

Same flags as section 2 of `CUDA-pascal-qwen-test-plan.md` (sm 61, NCCL on, Release), one build directory per tree,
targets `llama-server test-backend-ops llama-bench llama-batched-bench llama-perplexity`.

PASS: all build. For P also build a second tree with `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_NO_PACKED_REDUCE` (call it P0) and a third with `-DCMAKE_CUDA_FLAGS=-DGGML_CUDA_FATTN_VEC_PACKED_KQ` (PK); add `test-cuda-host-mapped` to the targets of U. A compile error is a result: report the first lines and stop. (Checked here with nvcc 12.6 for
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

With the existing driver (`scripts/pascal/pascal-qwen-shapes-test.py identity`), base = X, branch = C, then base = X, branch =
F, then base = X, branch = O with no switch, then base = B, branch = P with no switch (whole branch). Models Q4, Q36, Q38, ubatch 1, 2, 3, 4, 512, 2048, the production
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
  for t in X S; do (cd /tmp/p62-src/$t && python3 tests/pascal/tools/check.py > $OUT/strata-$t.txt); done
  (cd /tmp/p62-src/S && python3 tests/pascal/tools/check.py --check memcheck --limit 513)
  (cd /tmp/p62-src/S && python3 tests/pascal/tools/check.py --check racecheck --limit 1025)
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

## 9. PLE UVA: why the logits differ, and a cheaper load (tree U)

What is known (Codex's runs): with `LLAMA_QWEN4_PLE_UVA=1` (now also `LLAMA_PLE_UVA=1`; tensor mode also needs
`GGML_CUDA_PLE_TENSOR_GATHER=1`) the gathered PLE rows are identical, but the first probe that differs is `ffn_out-8`
after a matching `hc_mixed-8`, and load takes about 2x as long with +20.7 GiB pinned.

Claude's reading of the code, not proven on a GPU: in UVA mode the graph builds `ple_emb` on the GPU instead of copying it
in from the CPU split, so the graph allocator places compute tensors differently. About 74 fusion and in-place choices
in `fusion.cu` and `ggml-cuda.cu` depend on whether buffers overlap, and the fused and unfused kernels do not add in the
same order. One different choice is enough to change the logits. The alignment gates are unlikely to be the cause (all
compute tensors are 128-byte aligned and view offsets depend only on shapes).

9a. **Is it fusion? (one identity run)** Base = U without UVA, branch = U with UVA, both with
`GGML_CUDA_DISABLE_FUSION=1` added to the production environment, Q4, ubatch 1 and 512.
Result: if the hashes are now equal, the cause is a fusion or in-place choice (go to 9b to name it). If they still
differ, the cause is elsewhere (an all-reduce path, a copy); 9b finds that too.

9b. **Name the first different choice.** Same prompt, one decode step, both runs:

```
P="The capital of France is"
env $(cat $OUT/prod-env.txt) GGML_CUDA_DISPATCH_TRACE=3 \
  $U/bin/llama-completion -m $Q4 -p "$P" -n 2 --temp 0 --seed 42 -no-cnv <production -sm/-ts/-c/-fa args> 2> $OUT/dt-A.log
env $(cat $OUT/prod-env.txt) GGML_CUDA_DISPATCH_TRACE=3 LLAMA_PLE_UVA=1 GGML_CUDA_PLE_TENSOR_GATHER=1 \
  $U/bin/llama-completion -m $Q4 -p "$P" -n 2 --temp 0 --seed 42 -no-cnv <same args> 2> $OUT/dt-C.log
python3 tests/pascal-62/dispatch_diff.py $OUT/dt-A.log $OUT/dt-C.log > $OUT/dt-diff.txt; echo rc=$?
```

Report `dt-diff.txt`. It prints, per device and graph, the first nodes whose action (run / fuse-head / fuse-tail /
in place / pack-pair ...) differs, the nodes that exist in one run only (the PLE gather nodes are expected there), and
the first all-reduce whose path differs (`nccl-fp32`, `lp0029-fp32`, `lp0077-int8`, `nccl-bf16`, `internal`,
`meta-generic`). `rc=0` means the dispatch was the same, `rc=1` different, `rc=2` no trace lines (the env did not
reach the process). The fix (pin that choice to the same answer in both modes) comes back as a code change.

9c. **In-place registration (cheaper load).** U registers the mmapped file range itself as mapped host memory
(read-only) instead of allocating and filling a 20.7 GiB pinned copy. Same bytes, so the rows and the logits of UVA mode
do not change.

- `$U/bin/test-cuda-host-mapped`. PASS: every line ends `-> PASS`, including the new `file mapping registered in place`
  lines (they compare the in-place gather with the VRAM copy bit for bit).
- Load the production model with UVA on U, then on U with `LLAMA_PLE_UVA_COPY=1` (the old pinned copy). Record wall time
  to the first `server is listening` line, peak RSS (`/proc/<pid>/status` VmHWM), and the `LLAMA_PLE_UVA:` log line.
  PASS: the line says `file mapping registered in place` with no `cannot register` warning after it, RSS is about 20 GiB lower than with the copy, load is faster,
  and driver identity between the two (Q4, ubatch 1 and 512) gives equal hashes.
- If the line says `cannot register the PLE table in place, making a pinned copy`, report the CUDA error printed just
  before it (some kernels refuse `cudaHostRegisterReadOnly` on file pages); that run is then the old behaviour.

## 10. Fastest ubatch per context length (tree V)

The adaptive ubatch (0175) picks the largest ubatch that fits, not the fastest. `LLAMA_UB_SPEED_TABLE=<file>` caps each
prompt batch's ubatch by the KV length that batch ends at, from a measured table. One table per model; sections per GPU
set (`Quadro_P5000+Quadro_P5000`, `Quadro_P6000`, mixed, `*` for any), first match wins.

Use one GPU name or name fragment per selected device in split order. Recalibrate any old file
that collapsed repeated GPU names. A single-card key now applies only to a single GPU, and
`*` is the explicit fallback. With no match the normal memory-based ubatch selection remains active.
When using an explicit `-dev`, pass `--gpu` before the argument separator. The benchmark's
`gpu_info` can include unselected devices. Keep different split ratios and model settings in separate files.

For GP102 qualification, first run `test-ub-profile` and `python3 tests/pascal/ubatch/test_ub_calibrate.py`.
Then run step 10a separately for each installed layout. Use physical GPU UUIDs in
`CUDA_VISIBLE_DEVICES` to exclude auxiliary cards. Verify the startup log against the selected GPUs.

| Selected GPUs | Example section |
| --- | --- |
| Single P6000 | `Quadro_P6000` |
| Two P6000s | `Quadro_P6000+Quadro_P6000` |
| P5000 then P6000 | `Quadro_P5000+Quadro_P6000` |
| Four P6000s | `Quadro_P6000+Quadro_P6000+Quadro_P6000+Quadro_P6000` |

A four-card Linux tensor run must validate NCCL across all four ranks, including link topology,
collective correctness and free memory on each rank. The direct peer paths gated by lp0029
apply only to pairs. Check 1, 2 and 4 cards independently using the same model and prompts.
Include step 5 KLD, MTP acceptance, maximum image size after long text, cancellation and slot reuse.
The layout tests exercise selection only. GP102 timings and four-rank numerical parity require hardware.

10a. **Measure** (per model, per GPU set; idle GPUs, production `-sm`, `-fa`, cache types):

```
python3 tests/pascal/ubatch/ub_calibrate.py --bench $V/bin/llama-bench --model $Q4 --out $OUT/ub-q4.txt \
  --ubatch 128,256,512,1024,2048 --depth 0,2048,8192,16384,32768,65536,131072 --reps 3 -- <-sm/-ts/-fa/-ctk/-ctv args>
```

It keeps the largest ubatch unless a smaller one is more than 2 % faster at that depth, and keeps the sections of other
GPU sets already in the file. Repeat on a P6000 and a mixed pair if the lab has them (each adds its own section).

10b. **A/B.** `llama-bench -p 4096 -n 0 -d 0,32768,131072` and a long-prompt server run (100k tokens), D A A D:
V without the env (D) against V with `LLAMA_UB_SPEED_TABLE=$OUT/ub-q4.txt LLAMA_UB_KV_LOG=1` (A).
PASS: the A log shows `LLAMA_UB_SPEED_TABLE: N rows for '<key>'` with your GPUs' key and `speed table ubatch X (was Y)`
lines at the depths where the table picked a smaller ubatch; prefill tokens/s GAIN if both pairs are at or above +1 %,
REGRESSION if both are at or below -1 %. Numerics: a smaller ubatch changes the batching of prompt tokens, so compare
with KLD (step 5 rule), not hashes. Decode speed must be unchanged (the table only applies to prompt batches).

## 11. Packed warp sums (tree P, P0 and PK)

Same output by construction: each value meets the same partners in the same order as the old per-value butterfly.

- Ops: step 3 on P for `MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`. PASS as in step 3.
- Identity: driver identity, base = P0, branch = P, Q4, Q36, Q38, ubatch 1, 2, 3, 4, 8 and 512 (batches 2 to 8 are
  where mul_mat_vec_q has several sums per warp, as are MoE layers and MTP verify). PASS: every hash equal. Any
  difference is a bug: report model and ubatch and stop.
- Speed: `llama-bench -p 0 -n 128` and `llama-batched-bench -npl 1,2,4,8` on Q4 and Q38, D A A D, P0 (D) vs P (A).
  GAIN / REGRESSION rule of section 5.
- FA vec opt-in: driver identity base = P, branch = PK, Q4 and Q38, ubatch 1 and 2. PASS: hashes equal. Then decode
  speed at depth 4096, 32768 and 131072 (`llama-bench -p 0 -n 128 -d ...`), P (D) vs PK (A). It uses more registers for
  one-column decode (e.g. 144 to 213 for D128 q8_0), so it may lose; report both ways. It only matters where the vec
  kernel runs (shapes the DP4A tile routes do not take).

## 12. Where quantized data is still unpacked (tree U or later)

On sm_61 every quantized matmul already goes straight to DP4A (MMVQ, MMQ, few-row MMQ); no cuBLAS dequant path is taken
for the supported types. The places that still convert to F16/F32 are FA calls that the DP4A routes do not cover (for
example head size 128 or 512 with more than 16 query tokens, KV below 1024 at prefill, sinks, softcap, an indexed bias,
or K and V aliased) and a few matmul fallbacks. With `GGML_CUDA_DISPATCH_TRACE=1` each one prints a `DT-UNPACK` line:

```
env $(cat $OUT/prod-env.txt) GGML_CUDA_DISPATCH_TRACE=1 <server or bench run with production args> 2> $OUT/unpack.log
grep DT-UNPACK $OUT/unpack.log | sed 's/ name=[^ ]*//' | sort | uniq -c | sort -rn > $OUT/unpack-summary.txt
```

Report `unpack-summary.txt` per model (it is empty if nothing unpacks). For a `fattn_K_to_f16` line on a model with
q8_0 K at small batches, also try `GGML_CUDA_TILE_FUSED_Q8_MAX_TOKENS=32`, `64` and `128` (default 16): decode and
MTP-verify speed D A A D, and KLD (the DP4A route quantizes Q, so not bit-identical). The answer decides which routes
get extended next.

## 7. Server smoke on the production set

P with `prod-args.txt` and `prod-env.txt`: MTP on and off, a 100k-token prompt then an edit-and-regenerate, a context
shift, a disk cache restore, two concurrent chats. PASS: no error line, MTP acceptance within 2 points of X, decode
tokens/s within 1 % of X (D A A D).

## 8. Report

Per step: PASS / FAIL / NOT RUN with the reason, raw logs, and the sha of each binary. If a family fails, say which
commit to drop: each sha in the table is a rollback point, and the cleanup commits come before the fixes and the opt-ins.

## Qwen-VL shared-pool image test

In the dual P5000 test the Q8 projector warms up at 1472×1472. The largest
image can reach 2048×2048. With 711680 pool cells a 689049-token four-image
prompt reached 675874 text tokens, then failed during the first CUDA cuBLAS
workspace allocation. The pool fit now allows for graph growth and transient
FP32 workspace per GPU. This is a planning estimate, sensitive to model,
batch, GPU and available memory. It leaves the image token limit unchanged.

To qualify, use a fitted tensor-split Qwen3VL projector with GPU offload,
unified KV and pool scheduling. Compare the estimated projector allocation
and per-card margin with the ordinary fit. Verify the pool size from the
server log before constructing the request. Put text first, then four solid
color PNGs at 4032×3024, 3024×4032, 1920×1080 and 2048×1536. Ask for the
color order, repeat in a follow-up and check another text completion.
Disconnect two overlapping streams, then verify a new completion.
Check CUDA logs and sample VRAM during image encoding as well as text prefill.

On Qwen4 IQ4_XS, IQ4_NL K/V, MTP2, reserve ubatch 640 and base fit target
1664 MiB, test box 1's automatic fit added 512 MiB per GPU and yielded 607232 cells.
The four-image case passed at 258969 input tokens. On test box 2 the unchanged
binary with the same extra 512 MiB set manually yielded 613376 cells and
passed at 590745 input tokens. Both passed color recall, post-image text
and cancellation recovery. Do not add the manual 512 MiB again when using
the new planner. Recheck after changing hardware or image caps.
