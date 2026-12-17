#!/usr/bin/env bash
# Build Ollama from source with the Matilda Quokka llama.cpp patch.
# Usage: ./build-ollama.sh WORK_DIR [BACKENDS]   e.g. BACKENDS="rocm_v7_1" or "cuda_v13" (default: CPU only)
# Needs git, cmake >= 3.24, a C/C++ compiler and Go (version in Ollama's go.mod) in PATH; plus ROCm or CUDA for GPU backends.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$1"; BACKENDS="${2:-}"
OLLAMA_COMMIT="${OLLAMA_COMMIT:-6c4c2f5299689ae20fda5a140368c459159185e8}"  # pins llama.cpp b13085
mkdir -p "$WORK"

if [ ! -d "$WORK/ollama/.git" ]; then
    git init -q "$WORK/ollama"
    git -C "$WORK/ollama" remote add origin https://github.com/ollama/ollama.git
fi
git -C "$WORK/ollama" fetch -q --depth 1 origin "$OLLAMA_COMMIT"
git -C "$WORK/ollama" checkout -q --force FETCH_HEAD

# the llama.cpp commit Ollama pins must be the one the patch is made for
[ "$(cat "$WORK/ollama/LLAMA_CPP_VERSION")" = "b13085" ] || { echo "Ollama pins a different llama.cpp; rebase the patch" >&2; exit 1; }
"$HERE/../llamacpp/fetch-and-patch.sh" "$WORK/llama.cpp"

cd "$WORK/ollama"
args=(-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP="$WORK/llama.cpp")
[ -n "$BACKENDS" ] && args+=(-DOLLAMA_LLAMA_BACKENDS="$BACKENDS")
[ -n "${HIP_ARCHS:-}" ] && args+=(-DCMAKE_HIP_ARCHITECTURES="$HIP_ARCHS")
cmake -B build . "${args[@]}"
cmake --build build --parallel "${JOBS:-16}"
echo "built: $WORK/ollama/ollama (runtime payload in $WORK/ollama/build/lib/ollama)"
