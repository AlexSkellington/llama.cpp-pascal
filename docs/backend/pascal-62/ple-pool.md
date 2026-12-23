# PLE, shared KV fit and microbatch qualification

These changes extend the Pascal audit branch. The switches below are optional. No serving preset is changed by the branch.

## Mapped per-layer token embeddings

On Qwen4 with a Q8_0 per-layer table, a portable, registered mapping and tensor split, use `LLAMA_PLE_UVA=1 GGML_CUDA_PLE_TENSOR_GATHER=1` for the test. Leave both unset for the control. The second switch now gathers into the original mirrored input copies. The previous placement moved GET_ROWS into the main GPU graph. It changed tensor lifetimes and which MoE reductions fused, even with identical gathered rows.

The new scheduler keeps the CPU nodes in the allocation plan and skips their computation only after confirming support on each participating GPU. It copies the input IDs into the unused CPU result and submits a gather per GPU in stream order. The host-input fence keeps the IDs alive through consumption. Only a leading GET_ROWS and its full reshape in a two-split CPU-to-meta graph, a single copy lane, Q8_0 weights, contiguous vector IDs and mirrored contiguous output copies qualify. Callback evaluation, extra CPU readers and incompatible layouts keep their ordinary copy path. Mapping remains opt-in. A 20 GiB table can pin considerable system memory. Verify other services have sufficient RAM before enabling it.

Use an isolated Linux CUDA build on two visible devices. From the repository root, set `BIN` to the build's bin directory and `MODEL` to the Qwen4 GGUF. The model must have the Q8_0 PLE table. The probe forces tensor split 1,1, IQ4_NL K and V, FlashAttention and CPU placement of the PLE table. The model must fit the available GPUs.

```sh
c++ -std=c++17 -Iinclude -Iggml/include tests/pascal/tools/ple-probe.cpp \
    -L"$BIN" -Wl,-rpath-link,"$BIN" -lllama -lggml -lggml-base -o "$BIN/ple-probe"
LD_LIBRARY_PATH="$BIN:${LD_LIBRARY_PATH:-}" python3 tests/pascal/tools/ple_parity.py "$BIN/ple-probe" "$MODEL"
```

The runner launches independent processes. It requires dispatch messages for both devices only in the enabled process. It compares 37 full-vocabulary finite FP32 rows across prompt, decode and verification shapes, including repeated widths. A fallback cannot pass as a CUDA success. This checks exact parity at these shapes. Benchmark the server separately with speculation and image inputs. The first matched test box 2 tests showed no isolated server gain from this path.

## Microbatch profiles

`LLAMA_UB_SPEED_TABLE` supplies optional measured widths. A width above the reserve participates in the graph sizing probes even when it falls between regular steps. The unified cache uses the greater of the current position and the measured occupied KV bound when applying a profile to adaptive prompts. A missing profile retains the original fit-based selection. Use a separate table per model, KV format and deployment configuration. The device key distinguishes device order and count. A selected width still needs quality and speed testing. Changing prompt chunking can change numerical results.

## Shared pool

`LLAMA_KV_POOL_REFINE=1` tries to recover slack after the initial verified fit only for unified scheduled pools. It makes at most two additional probes, limits each increase to one eighth of the previous verified context, and skips gains below half a percent. It preserves per-device margins, the trained-context and slot ceiling, and alignment. A failed growth probe keeps the previous verified fit. More probes cost load time. The first test box 2 test was already within 10 MiB of its limiting margin and used the original fit. Test maximum image inputs near capacity before enabling on any system.

```sh
cmake --build build --target test-ub-profile test-kv-pool-fit
ctest --test-dir build -R 'test-(ub-profile|kv-pool-fit)$' --output-on-failure
python3 tests/pascal/ubatch/test_ub_calibrate.py
```

For rollback unset the listed switches, remove any experimental profile, and use the previous release binary. None of these changes requires new model files, changes to a system driver or new GPU clock settings.
