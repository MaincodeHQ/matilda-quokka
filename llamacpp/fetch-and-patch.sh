#!/usr/bin/env bash
# Fetch llama.cpp at the pinned commit and apply the Relay layer patch.
# Usage: ./fetch-and-patch.sh [DEST]   (default: ./llama.cpp)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${1:-$PWD/llama.cpp}"
LLAMA_CPP_COMMIT="${LLAMA_CPP_COMMIT:-aa16847d7c49c1094d076dc8e1cdd2413b485a98}"  # tag b13085

if [ ! -d "$DEST/.git" ]; then
    git init -q "$DEST"
    git -C "$DEST" remote add origin https://github.com/ggml-org/llama.cpp.git
fi
git -C "$DEST" fetch -q --depth 1 origin "$LLAMA_CPP_COMMIT"
git -C "$DEST" checkout -q --force FETCH_HEAD
git -C "$DEST" clean -qfd
for p in "$HERE"/patches/*.patch; do
    git -C "$DEST" apply "$p"
    echo "applied $(basename "$p")"
done
echo "llama.cpp $(git -C "$DEST" rev-parse --short HEAD) + Relay layer patch in $DEST"
