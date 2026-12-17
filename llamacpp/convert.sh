#!/usr/bin/env bash
# Convert the Hugging Face checkpoint to GGUF (BF16) and quantise.
# Usage: ./convert.sh SRC_DIR MODEL_DIR OUT_DIR [QUANT ...]   (default quants: Q8_0 Q4_K_M)
# SRC_DIR is the patched llama.cpp tree (built with build.sh cpu); needs python3 with the packages in
# SRC_DIR/requirements/requirements-convert_hf_to_gguf.txt.
set -euo pipefail
SRC="$1"; MODEL="$2"; OUT="$3"; shift 3
if [ $# -gt 0 ]; then QUANTS=("$@"); else QUANTS=(Q8_0 Q4_K_M); fi
BIN="${BIN:-$SRC/build-cpu/bin}"
NAME="${NAME:-Matilda-Quokka-1-40B}"
mkdir -p "$OUT"
BF16="$OUT/$NAME-BF16.gguf"
if [ ! -f "$BF16" ]; then
    python3 "$SRC/convert_hf_to_gguf.py" "$MODEL" --outtype bf16 --model-name "Matilda Quokka 1" --outfile "$BF16.part"
    mv "$BF16.part" "$BF16"
fi
for q in "${QUANTS[@]}"; do
    f="$OUT/$NAME-$q.gguf"
    [ -f "$f" ] || { "$BIN/llama-quantize" "$BF16" "$f.part" "$q" "${THREADS:-16}" && mv "$f.part" "$f"; }
done
ls -l "$OUT"
