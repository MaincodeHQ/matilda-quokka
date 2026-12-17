#!/bin/bash
# Reference vLLM server (the known-good recipe) on one MI355X, for the greedy comparison.
# Usage (on the GPU node): serve_vllm_ref.sh <checkpoint dir> <vllm plugin dir> [gpu index] [port]
set -euo pipefail
CKPT=${1:?checkpoint dir}; PLUGIN=${2:?vllm plugin dir}; GPU=${3:-5}; PORT=${4:-18472}
IMG=${IMG:-docker.io/vllm/vllm-openai-rocm:v0.23.0}
podman run -d --name "${NAME:-mq1-sglang-ref}" --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined --ipc=host --network host --log-driver k8s-file ${LOG:+--log-opt path=$LOG} \
  -e HIP_VISIBLE_DEVICES="$GPU" -e VLLM_ROCM_USE_AITER=0 \
  -v "$CKPT":/model:ro -v "$PLUGIN":/plugin:ro --entrypoint bash "$IMG" -c "
    cp -r /plugin /tmp/plugin && pip install -q --no-deps /tmp/plugin &&
    exec vllm serve /model --served-model-name matilda-quokka-1 --port $PORT --tensor-parallel-size 1 \
      --max-model-len 131072 --attention-backend TRITON_ATTN --block-size 1024 --linear-backend triton \
      --language-model-only --trust-remote-code --reasoning-parser qwen3 \
      --enable-auto-tool-choice --tool-call-parser qwen3_coder"
