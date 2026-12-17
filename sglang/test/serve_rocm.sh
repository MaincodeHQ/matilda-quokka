#!/bin/bash
# Test server on one MI355X: SGLang ROCm image + this plugin, checkpoint mounted read-only.
# Usage (on the GPU node): serve_rocm.sh <checkpoint dir> [gpu index] [port] [extra sglang args...]
set -euo pipefail
CKPT=${1:?checkpoint dir}; GPU=${2:-4}; PORT=${3:-18471}; shift $(( $# < 3 ? $# : 3 ))
HERE=$(cd "$(dirname "$0")/.." && pwd)
IMG=${IMG:-docker.io/lmsysorg/sglang:v1.0.0-rocm10-mi35x}
NAME=${NAME:-mq1-sglang-test}
podman run -d --name "$NAME" --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined --ipc=host --network host --log-driver k8s-file ${LOG:+--log-opt path=$LOG} \
  -e HIP_VISIBLE_DEVICES="$GPU" -e SGLANG_USE_AITER="${SGLANG_USE_AITER:-0}" \
  -v "$CKPT":/model:ro -v "$HERE/plugin":/plugin:ro ${PODMAN_ARGS:-} --entrypoint bash "$IMG" -c "
    cp -r /plugin /tmp/plugin && pip install -q --no-deps /tmp/plugin &&
    exec python3 -m sglang.launch_server --model-path /model --served-model-name matilda-quokka-1 \
      --host 0.0.0.0 --port $PORT --tp-size 1 --context-length 131072 \
      --attention-backend ${ATTN:-triton} --mem-fraction-static 0.85 \
      --reasoning-parser qwen3 --tool-call-parser qwen3_coder $*"
