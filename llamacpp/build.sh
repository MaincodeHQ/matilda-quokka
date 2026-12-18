#!/usr/bin/env bash
# Build the patched llama.cpp. Usage: ./build.sh SRC_DIR [cpu|hip|cuda|vulkan] [BUILD_DIR]
# hip: set GPU_TARGETS (default gfx950); cuda: set CMAKE_CUDA_ARCHITECTURES if needed.
set -euo pipefail
SRC="$1"; BACKEND="${2:-cpu}"; BUILD="${3:-$SRC/build-$BACKEND}"
JOBS="${JOBS:-16}"
args=(-DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF)
case "$BACKEND" in
    cpu)    ;;
    hip)    export HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"
            args+=(-DGGML_HIP=ON -DGPU_TARGETS="${GPU_TARGETS:-gfx950}") ;;
    cuda)   args+=(-DGGML_CUDA=ON) ;;
    vulkan) args+=(-DGGML_VULKAN=ON) ;;
    *) echo "unknown backend $BACKEND" >&2; exit 1 ;;
esac
cmake -S "$SRC" -B "$BUILD" "${args[@]}"
cmake --build "$BUILD" --config Release -j "$JOBS" --target llama-cli llama-mtmd-cli llama-server llama-quantize llama-perplexity llama-completion llama-bench llama-tokenize
echo "binaries in $BUILD/bin"
