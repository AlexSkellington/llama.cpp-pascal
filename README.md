# llama.cpp for NVIDIA Pascal

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Patch table](https://github.com/AlexSkellington/llama.cpp-pascal/actions/workflows/pascal-patches.yml/badge.svg?branch=pascal)](https://github.com/AlexSkellington/llama.cpp-pascal/actions/workflows/pascal-patches.yml)

A fork of [llama.cpp](https://github.com/ggml-org/llama.cpp) by Alex_C.T that makes current models run fast on NVIDIA
Pascal cards (Quadro P-series, GTX 10-series, Tesla P-series), on one card or split over two.

Pascal has no tensor cores, but it has fast 8-bit integer instructions (`DP4A`). This fork moves the heavy work of a
model onto them: matrix multiplication, attention and the vision projector. It adds a tensor split over two cards, a
context that fits itself to the memory you have, and speculative decoding tuned for these cards.

**[Download the source (zip)](https://github.com/AlexSkellington/llama.cpp-pascal/archive/refs/heads/pascal.zip)** ·
[Models](#models) · [Install](#install) · [Run](#run-a-model) · [What is different](#what-is-different) · [All patches](docs/backend/pascal/README.md)

## Speed

Two Quadro P5000 (16 GB each), one chat, IQ4_XS models split over both cards with their draft heads. Measured in December 2026.

| Model | Reading the prompt | Writing |
|---|---|---|
| Qwen4-35B-A3B | 1,357 tokens/s | 98 tokens/s |
| Qwen3.6-35B-A3B | not measured in this run | 133 to 150 tokens/s |
| Qwen3.8-27B | 453 tokens/s | 46 to 57 tokens/s |

Prompts had about 2,600 words. Writing speed depends on the text, because the draft head guesses some texts better than others.

## Models

Ready to run, quantized by Alex_C.T for this fork: weights in formats that run on DP4A, the draft head inside the model file, and a
vision projector for images.

| Model | Download | Fits | KLD on chats / code / Wikipedia |
|---|---|---|---|
| Qwen4-35B-A3B | [Alex-CT/Qwen4-35B-A3B-Pascal-GGUF](https://huggingface.co/Alex-CT/Qwen4-35B-A3B-Pascal-GGUF) | two 16 GB cards, plus about 22 GB of main memory | 0.0321 / 0.0254 / 0.0427 |
| Qwen3.6-35B-A3B | [Alex-CT/Qwen3.6-35B-A3B-Pascal-GGUF](https://huggingface.co/Alex-CT/Qwen3.6-35B-A3B-Pascal-GGUF) | two 16 GB cards | 0.0125 / 0.0665 / 0.0152 |
| Qwen3.8-27B | [Alex-CT/Qwen3.8-27B-Pascal-GGUF](https://huggingface.co/Alex-CT/Qwen3.8-27B-Pascal-GGUF) | two 16 GB cards | 0.0832 / 0.0124 / 0.0161 |
| Gemma 4 E4B | [Alex-CT/gemma-4-E4B-QAT-Q4_0-GGUF](https://huggingface.co/Alex-CT/gemma-4-E4B-QAT-Q4_0-GGUF) | one card with 8 GB or more | not measured |

KLD is the distance to the unquantized model, 0 means the same probabilities for the next word. How it was measured, the median and the
speed are on each model page. All models: [huggingface.co/Alex-CT](https://huggingface.co/Alex-CT). Example with images and the draft head:

```bash
hf download Alex-CT/Qwen3.8-27B-Pascal-GGUF --local-dir ./Qwen3.8-27B

./bin/llama-server -m ./Qwen3.8-27B/Qwen3.8-27B-Pascal-IQ4_XS.gguf \
    --mmproj ./Qwen3.8-27B/mmproj-Qwen3.8-27B-Pascal-Q8_0.gguf \
    -ngl 99 -sm tensor --fit on -c 0 -np 4 --spec-type draft-mtp
```

## Install

### Download

**[Download for Linux x64](https://github.com/AlexSkellington/llama.cpp-pascal/releases/latest/download/llama.cpp-pascal-linux-x64.tar.xz)** (745 MB, CUDA and NCCL included, no CUDA Toolkit needed) · [all versions](https://github.com/AlexSkellington/llama.cpp-pascal/releases)

```bash
curl -LO https://github.com/AlexSkellington/llama.cpp-pascal/releases/latest/download/llama.cpp-pascal-linux-x64.tar.xz
tar xf llama.cpp-pascal-linux-x64.tar.xz
cd llama.cpp-pascal
./bin/llama-server -m model.gguf -ngl 99
```

It needs a Pascal card with compute capability 6.1 (GP102 to GP108), NVIDIA driver 580, a CPU with AVX2 and glibc 2.38 or newer
(Ubuntu 24.04, Debian 13). To update, download it again. On an older system, build it yourself:

### What you need to build

- Linux (tested) and a Pascal card with a DP4A unit: compute capability 6.1 (GP102 to GP108)
- NVIDIA driver 580, the last branch that supports Pascal
- CUDA Toolkit 12.x (tested with 12.9). CUDA 13 can no longer build for Pascal
- CMake, a C++17 compiler and, for two cards, [NCCL](https://developer.nvidia.com/nccl)

### Build

```bash
git clone --depth 1 -b pascal https://github.com/AlexSkellington/llama.cpp-pascal.git
cd llama.cpp-pascal

cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build -j --target llama-server llama-cli
```

With one card, use `-DGGML_CUDA_NCCL=OFF`. The CUDA kernels take several minutes to compile.
Other systems and backends build as in upstream: see [docs/build.md](docs/build.md).

### Update your build

```bash
git pull
cmake --build build -j --target llama-server llama-cli
```

## Run a model

One card:

```bash
./build/bin/llama-server -m model.gguf -ngl 99
```

Two cards, each layer split over both, with the largest context that fits:

```bash
./build/bin/llama-server -m model.gguf -ngl 99 -sm tensor --fit on -c 0 -np 4
```

Then open `http://localhost:9931` for the chat page, or use the OpenAI-compatible API under `http://localhost:9931/v1`.
All server options are in [tools/server/README.md](tools/server/README.md).

**Which format to pick:** `IQ4_XS` for most weights and `Q8_0` for sensitive layers. Both run on DP4A.
`F16` and `BF16` weights are slow on Pascal, because it has no fast 16-bit float math.

## What is different

Every change to upstream is a patch in one of these categories. Each page lists its patches with what they do, their
switch and their state.

| Category | What it does |
|---|---|
| [mmq](docs/backend/pascal/mmq.md) | Prompt reading: DP4A kernels for quantized matrix multiplication |
| [mmvq](docs/backend/pascal/mmvq.md) | Writing: quantized matrix-vector kernels, tuned per format and shape |
| [fattn](docs/backend/pascal/fattn.md) | Attention on DP4A, with a quantized context |
| [fusion](docs/backend/pascal/fusion.md) | Several small steps joined into one kernel |
| [meta](docs/backend/pascal/meta.md), [allreduce](docs/backend/pascal/allreduce.md) | Tensor split over two cards and the direct exchange between them |
| [fit](docs/backend/pascal/fit.md) | Largest context that fits, one context pool shared by all chats, settings saved next to the model |
| [load](docs/backend/pascal/load.md) | Models straight from disk to the GPUs, without filling the RAM |
| [ubatch](docs/backend/pascal/ubatch.md) | Batch size that adapts to the context length |
| [spec](docs/backend/pascal/spec.md) | Speculative decoding with embedded draft heads |
| [sampling](docs/backend/pascal/sampling.md) | Picking the next token on the card |
| [server](docs/backend/pascal/server.md) | Prompt cache on disk, checkpoints, faster model switching |
| [gdn](docs/backend/pascal/gdn.md), [hc](docs/backend/pascal/hc.md), [indexer](docs/backend/pascal/indexer.md), [ple](docs/backend/pascal/ple.md) | Special layers of the Qwen model families |
| [mtmd](docs/backend/pascal/mtmd.md) | Images: the vision projector split over both cards |
| [diag](docs/backend/pascal/diag.md) | Tools to measure and debug |

## See what is running, or turn it off

Every patch has an id, a name, a description, a switch and a counter. The counter shows whether the patch fired on your
model. The list only holds patches whose code your model reached, so a patch that is missing there did not run.

```bash
# what fired in a running server
curl http://localhost:9931/pascal/patches
# with several models (router mode), name the loaded one
curl 'http://localhost:9931/pascal/patches?model=NAME&autoload=false'

# the same when a program ends
LLAMA_PASCAL_REPORT=1 ./build/bin/llama-cli -m model.gguf -p "Hello" -n 32

# turn patches off by id, for example to find the cause of a problem
LLAMA_PASCAL_OFF=0210,0068 ./build/bin/llama-server -m model.gguf -ngl 99
```

Turn off one patch or one category at a time. The `fit` patches size the context to your memory: without them, set a
fixed context such as `-c 32768`, or a large model runs out of memory.

Patches inside a GPU kernel cannot be switched while the program runs. They have a build switch instead, shown in the
tables of the category pages. This builds without patch 0036:

```bash
cmake -B build -DCMAKE_CUDA_FLAGS=-DPASCAL_BUILD_OFF_0036
```

All environment switches, with defaults, are in [switches.md](docs/backend/pascal/switches.md).

## Report a problem

Open an [issue](https://github.com/AlexSkellington/llama.cpp-pascal/issues) with your card, driver, model and command,
the output of `/pascal/patches`, and whether it also happens with the suspected patch turned off.

## Contribute

A new patch needs a clear name, a description, a switch and a counter (see [ggml-pascal.h](ggml/include/ggml-pascal.h)),
a row in [patches.json](docs/backend/pascal/patches.json) and its code in the folder of its category. Check it with:

```bash
python3 scripts/pascal/patches.py
```

Please add measurements with the card, the model and the command. General llama.cpp changes belong
[upstream](https://github.com/ggml-org/llama.cpp).

## Credits and license

[MIT](LICENSE), like upstream. Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and
[ggml](https://github.com/ggml-org/ggml) by their authors. Parts adapted from other projects keep their license files
next to the code, for example [SageAttention](ggml/src/ggml-cuda/pascal/fattn/sageattention).

Libraries used by upstream: [cpp-httplib](https://github.com/yhirose/cpp-httplib) (MIT),
[wuffs](https://github.com/google/wuffs) (Apache 2.0 / MIT), [nlohmann/json](https://github.com/nlohmann/json) (MIT),
[miniaudio](https://github.com/mackron/miniaudio) (public domain),
[subprocess.h](https://github.com/sheredom/subprocess.h) (public domain).
