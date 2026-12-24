#!/bin/bash
# Portable Linux package of this fork for Pascal cards: engine, CUDA runtime, NCCL and their licenses in one archive.
#
#   scripts/pascal/release.sh [OUT_DIR]
#
# Runs on every x86-64 CPU with AVX2 and on a glibc at least as new as the build machine's. Needs the CUDA 12 toolkit
# (CUDACXX or nvcc in PATH) and NCCL. HF_UI_VERSION=b<N> picks the upstream release the chat page is taken from.
set -euo pipefail
cd "$(dirname "$0")/../.."
OUT=$(realpath -m "${1:-dist}"); NAME=llama.cpp-pascal-linux-x64; P=$OUT/llama.cpp-pascal; B=build-release
NVCC=${CUDACXX:-$(command -v nvcc)}; CUDA=$(dirname "$(dirname "$(realpath "$NVCC")")")

cmake -B $B -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
    -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER="$NVCC" -DLLAMA_BUILD_TESTS=OFF \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN/../lib;$ORIGIN'
cmake --build $B -j "$(nproc)" --target llama-server llama-cli llama-quantize

[ ! -e "$P" ] || { echo "$P exists already, remove it first"; exit 1; }
mkdir -p "$P/bin" "$P/lib" "$P/licenses"
cp $B/bin/llama-server $B/bin/llama-cli $B/bin/llama-quantize "$P/bin/"
cp -P $B/bin/*.so* "$P/lib/"
# the exact libraries the build links against; NVIDIA lists the three CUDA ones as redistributable when unmodified
for l in libcudart.so.12 libcublas.so.12 libcublasLt.so.12 libnccl.so.2 libgomp.so.1; do
    s=$(LD_LIBRARY_PATH="$CUDA/lib64:${LD_LIBRARY_PATH:-}" ldd "$P/lib/libggml-cuda.so" $B/bin/*.so | awk -v l="$l" '$1 == l && $3 ~ /^\// {print $3; exit}')
    [ -n "$s" ] || s=$(ldconfig -p | awk -v l="$l" '$1 == l {print $NF; exit}')
    [ -n "$s" ] || s=$(find "$CUDA/" -name "$l" | head -1)
    [ -n "$s" ] || { echo "$l not found"; exit 1; }
    cp -L "$s" "$P/lib/$l"
done
cp LICENSE "$P/licenses/llama.cpp-LICENSE.txt"
cp licenses/* "$P/licenses/" 2>/dev/null || true
cp ggml/src/ggml-cuda/pascal/fattn/sageattention/LICENSE "$P/licenses/SageAttention-LICENSE.txt"
cp "${CUDA_EULA:-$(ls /usr/share/doc/cuda-cudart-12-*/copyright | tail -1)}" "$P/licenses/NVIDIA-CUDA-EULA.txt"
cp "${NCCL_LICENSE:-/usr/share/doc/libnccl2/copyright}" "$P/licenses/NCCL-LICENSE.txt"
git rev-parse HEAD > "$P/COMMIT" 2>/dev/null || cp FORK-COMMIT "$P/COMMIT"

cat > "$P/README.txt" <<'E'
llama.cpp for NVIDIA Pascal (Alex_C.T)

Needs: Linux x86-64 with glibc 2.38 or newer (Ubuntu 24.04), a CPU with AVX2, NVIDIA driver 580 and a Pascal card with
compute capability 6.1. CUDA and NCCL are included.

One card:   ./bin/llama-server -m model.gguf -ngl 99
Two cards:  ./bin/llama-server -m model.gguf -ngl 99 -sm tensor --fit on -c 0 -np 4
Then open http://localhost:8080

Guide, patches and problem reports: https://github.com/AlexSkellington/llama.cpp-pascal
E
tar -C "$OUT" -cf - llama.cpp-pascal | xz -T0 -6 > "$OUT/$NAME.tar.xz"
(cd "$OUT" && sha256sum $NAME.tar.xz > $NAME.tar.xz.sha256 && ls -la $NAME.tar.xz && cat $NAME.tar.xz.sha256)
