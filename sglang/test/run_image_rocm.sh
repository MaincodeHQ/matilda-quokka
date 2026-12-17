#!/bin/bash
# Run the built ROCm image (Containerfile.rocm) on one GPU, as a user would.
# Usage (on the GPU node): run_image_rocm.sh <checkpoint dir> [gpu index] [port] [extra sglang args...]
set -euo pipefail
CKPT=${1:?checkpoint dir}; GPU=${2:-4}; PORT=${3:-18471}; shift $(( $# < 3 ? $# : 3 ))
IMG=${IMG:-localhost/matilda-quokka-1-sglang:rocm}
podman run -d --name "${NAME:-mq1-sglang-test}" --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined --ipc=host -p "$PORT":30000 --log-driver k8s-file ${LOG:+--log-opt path=$LOG} \
  -e HIP_VISIBLE_DEVICES="$GPU" -v "$CKPT":/model:ro ${PODMAN_ARGS:-} "$IMG" \
  --tp-size 1 --context-length 131072 --mem-fraction-static 0.85 "$@"
