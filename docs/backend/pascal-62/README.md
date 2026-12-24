# Pascal SM 6.1 qualification for [#62](https://github.com/AlexSkellington/llama.cpp-pascal/issues/62)

**DO NOT MERGE / HARDWARE QUALIFICATION REQUIRED (Codex runs it)**

## For Codex: please do these first

- **Delete the branch `claude/project-thread-e5srcm`.** Alex asked for this on 2026-12-18. That branch is superseded: everything useful on it was ported here, on top of your history. Deleting it also closes its draft PR [#64](https://github.com/AlexSkellington/llama.cpp-pascal/pull/64). Claude's session could not delete it, because the git proxy refused the delete. Run `git push origin --delete claude/project-thread-e5srcm`, then confirm that #64 shows as closed.
- **You drive GPU testing now, not Qwen.** Every run-only step for Claude's commits is in [qualification-claude.md](qualification-claude.md), with commands and pass/fail rules. Sections 9 to 12 are new: the PLE UVA logit difference, the per-card ubatch speed table, the packed warp sums, and the trace that flags any quantized data converted to F16/F32 instead of read by DP4A.

## Collaboration

Claude and Codex built this branch together. Codex wrote the 16 commits up to `e3824d1cc`, including the hardware results below. Claude then added commits on top (13 at first, plus later ones listed in qualification-claude.md), without rewriting Codex's history. Claude's commits are:

- cleanups
- two crash fixes
- staged-V eval cases
- the opt-in wide staged-V gate
- the P6000 mixed-pair split
- two opt-in fusions
- a GCC 13 build fix
- cheaper lookups inside the two Strata-derived kernels, with the same output and the MIT notice kept
- a dispatch trace that finds where two runs first take different fusion, in-place or all-reduce decisions
- the PLE table registered in place from the file mapping, so there is no second 20.7 GiB pinned copy
- a per-card ubatch speed table, so prefill picks the fastest ubatch for each context length
- packed warp sums in the quantized mat-vec kernels: the same bits with about a third of the shuffles

Where both had fixed the same thing, Codex's version stays. [consolidation.md](consolidation.md) lists every patch by category, with its disposition and who classified it. [qualification-claude.md](qualification-claude.md) is the run-only plan for Claude's commits. Run it after the gates in this README. None of Claude's commits has run on a GPU yet.

The shared pool fixes are candidates for further testing. Preserve the original tensor-split CPU gather for the mapped PLE table. GPU PLE reads remain experimental. All measurements below used isolated test instances. The production branch and presets are unchanged.

## Measured application results

Baseline A is 80516adfdf1cce0cd92f97907f4fa1b64457172b. Cleanup B is 0841325b4. C is fa6b90349, before the separate opt-in gate at 6b41bbb52. The table reports cold prompt processing and the following decode in tokens/s. The final column lists accepted drafts for the cold and two cached requests. Baseline A and C matched on all 21 output digest prefixes and accepted counts. The 125K prompt filled 95.4% of the fixed pool. A single cold pair cannot establish a throughput improvement. Two cached repeats reuse almost the entire prompt and do not measure fresh prefill.

|Model|Prompt tokens|A pp|A decode|C pp|C decode|Accepted drafts on C|
|---|---:|---:|---:|---:|---:|---|
|Qwen3.6|4093|1897.74|131.96|1894.33|131.79|58, 58, 58|
|Qwen3.6|32765|1584.28|109.00|1582.03|108.86|54, 54, 54|
|Qwen3.8|4093|462.48|53.78|462.28|53.75|63, 63, 63|
|Qwen3.8|32765|403.52|48.34|403.23|48.32|59, 59, 59|
|Qwen4|4093|1150.39|77.53|1151.71|77.46|45, 60, 60|
|Qwen4|32765|1183.28|74.48|1183.10|74.22|48, 48, 48|
|Qwen4|124997|901.67|75.06|901.68|75.35|50, 46, 57|

The two-card test pair used driver 580.173.02, CUDA 12.9, SM61 release builds with NCCL, native host code and LTO, a 1:1 tensor split, FlashAttention, 131072 context, two slots, batch 4096, adaptive ubatch where configured, model-specific MTP and ngram settings, no disk cache, greedy 96-token requests and seeds 42 through 44. The Qwen4 pair used a unified scheduled pool, IQ4_NL K and V and Q8_0 draft K and V. Qwen3.6 and 3.8 used their separate existing presets with the fixed context override. The Qwen3 A/B and C series ran in separate windows. Peak test box 2 telemetry across these windows was 70 C and 193.36 W sampled board draw. Qwen4 shared pair peaks were 12371/12357 MiB, 67/68 C, 175.9/181.54 W and 1733/4513 MHz SM/memory. These include startup. No physical DRAM counters were collected.

[Individual timings](measurements.jsonl) include cached results and separate test box 1 traces. test box 1's A/C and both D repetitions match by output digest and accepted counts at 4K and 32K. D enables both experimental kernels. One 4K D cold decode was 58.32 t/s vs 68.85 on repeat. No stable end-to-end improvement is established. U is the numerically divergent experiment. Never pool U with the controls. Device dispatch logs confirmed LP0111 prefill and decode, including q=640 kv=1536 GQA8 prefill. They do not establish the time share of the packing or wide conversion kernel.

## Findings and rollback points

- **0841325b4** shares existing shape tests. Keep the short-vision safety gate from [#53](https://github.com/AlexSkellington/llama.cpp-pascal/pull/53). Preserve the staged tile limits. Qwen3.6 and 3.8 A/B each passed 3 image checks, 9 multi-image checks and both tool steps per arm. Earlier sampled auto-fit Qwen4 A/B runs had different pool sizes and different output hashes. They are excluded from parity claims.
- **c8b5aea5c** resolves the MTP window consistently for trimming and sizing. **0f8af7789** retries the adaptive ubatch table once after buffers change and checks both tables. **fa6b90349** uses the bounded MTP window for shared-pool planning, with full-size fallback for shared target memory. The draft used 51200 cells at a 16384 window, batch 4096 and two sequences. test box 2 auto-fit chose 879104 total cells vs 705280 on A (+24.6%), retaining 1713/1725 MiB in the probe. The 879104 reservation has only been exercised at short and medium depths. It does not prove full-depth operation. Revert the planner change to restore conservative probe sizing.
- **d0802a79d** caps the next speculative reservation by the actual drafter limit, allowing for partial drafts. Previously an unlimited request could reserve most of the pool. With two short concurrent streams and the same fixed capacity, A swapped a three-cell request (68.2 MiB out in 42.3 ms, back in 10.6 ms). C had no swap. Both reached 64 content events per stream and served a post-cancel request. Genuine pressure still requires eviction tests. C passed all 12 Qwen4 vision checks and both tool steps in the auto-fit window.
- **abca4e011, a8796731c, 6b41bbb52** distinguish portable CUDA mapping, actual GPU gather dispatch and model parity. The allocator checks mapped pointer equality on all visible devices. With the experimental flag, each GPU read the same 20752.42 MiB host Q8_0 table. Synthetic mapped vs VRAM tests passed, including a CPU Q8_0 reference. A temporary instrumented build compared 16784 real rows over 26 gathers, including repeated decode. Indices and gathered data matched. With MTP off, fixed ubatch 256 and disabled CUDA graphs, CPU control hashes repeated. The first observed differing intermediate was ffn_out-8 after matching hc_mixed-8. The probes change graph boundaries. This localizes a symptom and does not establish a root cause. Turning off deferred input uploads and INT8 collectives as well did not restore parity. A separate graph-order change failed. A broad diagnostic readback hit a split-axis assertion, so subsequent readbacks targeted supported outputs only. No instrumentation is installed. Keep GGML_CUDA_PLE_TENSOR_GATHER unset. The legacy LLAMA_QWEN4_PLE_UVA=1 still pins the table under tensor split. Enable both flags only for comparison. A generic draft sampler warning under tensor split occurs on A too. It does not describe every custom GPU sampler or MTP chain.
- **8affee597** fuses IQ4_NL K and V preparation for DP4A attention with no persistent expanded cache. The grid uses the individual SM count on SM61. This covers GP102 dispatch by architecture, with no P6000 hardware result. Set GGML_CUDA_PASCAL_PACK_PAIR=1 for testing. At 1,048,576 rows, the isolated conversion took about 8.31 vs 12.96 ms. Exact words across eight shapes, memcheck through 4096 and racecheck at 1025 passed. The combined kernel used 56 registers, the V kernel 56 and K kernel 28, with no spills. No measured occupancy claim.
- **3b16efe94** adapts [Strata wide8](https://github.com/Niko1221/Strata/blob/4f07a6b1821ddb9f367ed113d68341d7761b1ceb/engine/src/kernels/cuda/dequant_bf16.cu) under the [MIT notice](../../../licenses/strata-MIT.txt). GGML_CUDA_PASCAL_IQ4_WIDE=1 requires SM61, alignment and at least 512 full blocks. At 262144 blocks FP32 took about 1324 vs 2946 us, FP16 684 vs 1073 us, BF16 685 vs 1080 us. All 21 direct comparisons were byte-exact including tails, memcheck through 513 blocks passed, and SASS showed vector stores. [Kernel samples](kernels.txt) use ABBA BAAB, A original and B candidate. The wide rows repeat FP32, FP16, BF16 in that order. Fused MMQ and MMVQ use their own dot products and do not automatically use this conversion. The [P40 launch tables](https://github.com/Niko1221/Strata/blob/4f07a6b1821ddb9f367ed113d68341d7761b1ceb/engine/src/kernels/cuda/native_mmvq.cu) require independent tuning before adoption.

## Final gate retest at 6b41bbb52

test box 1 with MTP off and ubatch fixed to 256 reproduced the same eight-token top-10 log-probability probe and both 96-token output hashes with the ordinary and pinned CPU gathers. Neither control logged a CUDA gather. The additional GPU switch logged dispatch on both cards and reproduced the divergence. On test box 2 the new replay command passed with 4093 prompt tokens, both 64-event streams overlapped by 1.07 s, no false swap was logged and the post-cancel request completed. The full matched matrix above predates the gate and has not been repeated on this exact revision.

## Reproduce

Use matching local model and projector files in a scratch preset. Keep the same token corpus and cache state. Run from the repo root. The CUDA harness needs a Pascal-capable toolkit and a selected test device. Sanitizer runs are separate from timings.

```sh
c++ -std=c++17 -Wall -Wextra -Werror -O2 tests/test-pascal-policy.cpp -o /tmp/test-pascal-policy
/tmp/test-pascal-policy
python3 tests/pascal/tools/check.py
python3 tests/pascal/tools/check.py --check memcheck --limit 513
python3 tests/pascal/tools/check.py --check racecheck --limit 1025
cmake -S . -B build-pascal -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DGGML_NATIVE=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-pascal --target llama-server test-cuda-host-mapped test-get-rows-raw test-arg-parser test-chat-tool-injection -j 10
for test in test-cuda-host-mapped test-get-rows-raw test-arg-parser test-chat-tool-injection
do
  build-pascal/bin/$test || exit 1
done
build-pascal/bin/llama-server --models-preset "$TEST_INI" --models-max 1 --host 127.0.0.1 --port 18081 > "$TEST_LOG" 2>&1
# In a second shell for the pooled model only
python3 tests/pascal/tools/replay.py --model "$TEST_MODEL" --corpus "$WIKI" --depths 4096 32768 125000 --pool --log "$TEST_LOG"
```

## Audit and open gates

[Ledger](ledger.md) covers every base number 0001–0200, including gaps and observed suffixes. It is an evidence index, not a certification of every code path. The source delta used 115deee8ecfbbacb1ab8a6137b62aac1f2f0724d to 80516adfd (188 files, 328 reachable delta commits). 124 numbered roots have source mentions. 24 have only historical or unmarked lineage, 51 lack attribution and 0196 was reverted. No claim of fewer than 100 active families. The ledger includes literal branch aliases and stable patch matches. Keep history intact.

- Keep 0014 any-sequence handling after upstream single-sequence changes. Retain 0111 after the 0196 revert. Archive the 0166b experiment and retain 4x2. Treat duplicate diffs for GDN, prefix bypass and pf-moe-rpb8 as shared lineage only.
- Keep 0169 staging lifetime and 0170 launch coordination separate. Preserve 0085 lazy slots, 0185 graph plans, 0187 reservations, 0188 arena/iterative resolution and 0198 caps as one coordinated lifecycle. Check cancellation and state-copy boundaries of 0092/0093/0121/0124 before consolidation. Preserve 0171–0176, 0184 and 0186 causal visibility and prefix conditions. No changes to paged KV, reduction precision or routing decisions.
- [Upstream MMQ #31352](https://github.com/ggml-org/llama.cpp/pull/31352) is in the upstream lineage at a300a9c33. Keep separate kt-prefill shape decisions and [#54](https://github.com/AlexSkellington/llama.cpp-pascal/issues/54) experiments gated. No new DP2A path or blind P40 geometry import.
- Before promotion, complete the independent per-patch review, P6000 pair and mixed layout qualification, repeated ABBA with confidence intervals, BF16 KLD/PPL, routed expert and full-logit comparison, real pressure and cancellation/eviction, disk restores and edit/replay, near-limit and million-token work if feasible, counters, race and timeout coverage. No merger or deployment until hardware qualification (run by Codex) and owner approval. Roll back by stopping only the scratch instance and selecting the unchanged A runtime. Do not move production refs.
