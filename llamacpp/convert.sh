#!/usr/bin/env bash
# Convert the Hugging Face checkpoint to GGUF: BF16, quantisations, and the image projector (mmproj).
# Usage: ./convert.sh SRC_DIR MODEL_DIR OUT_DIR [TARGET ...]   (default targets: Q8_0 Q4_K_M mmproj)
# A TARGET is a llama-quantize type (made from the BF16 file, which is converted first) or "mmproj"
# (Matilda-Quokka-1-40B-mmproj-F16.gguf, the image tower; needs no text conversion).
# SRC_DIR is the patched llama.cpp tree (built with build.sh cpu); needs python3 with the packages in
# SRC_DIR/requirements/requirements-convert_hf_to_gguf.txt.
set -euo pipefail
SRC="$1"; MODEL="$2"; OUT="$3"; shift 3
if [ $# -gt 0 ]; then TARGETS=("$@"); else TARGETS=(Q8_0 Q4_K_M mmproj); fi
BIN="${BIN:-$SRC/build-cpu/bin}"
NAME="${NAME:-Matilda-Quokka-1-40B}"
mkdir -p "$OUT"
BF16="$OUT/$NAME-BF16.gguf"
for t in "${TARGETS[@]}"; do
    if [ "$t" = mmproj ]; then
        f="$OUT/$NAME-mmproj-F16.gguf"
        [ -f "$f" ] || { python3 "$SRC/convert_hf_to_gguf.py" "$MODEL" --mmproj --outtype f16 --model-name "Matilda Quokka 1" \
            --outfile "$f.part" && mv "$f.part" "$f"; }
        continue
    fi
    if [ ! -f "$BF16" ]; then
        python3 "$SRC/convert_hf_to_gguf.py" "$MODEL" --outtype bf16 --model-name "Matilda Quokka 1" --outfile "$BF16.part"
        mv "$BF16.part" "$BF16"
    fi
    f="$OUT/$NAME-$t.gguf"
    [ "$t" = BF16 ] || [ -f "$f" ] || { "$BIN/llama-quantize" "$BF16" "$f.part" "$t" "${THREADS:-16}" && mv "$f.part" "$f"; }
done
ls -l "$OUT"
