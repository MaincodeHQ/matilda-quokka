#!/usr/bin/env bash
# Usage: ./run.sh rocm|cuda MODEL [extra vllm serve flags]
#   MODEL is a local checkpoint directory or a Hugging Face repo id (e.g. Maincode/Matilda-Quokka-1-40B).
# Env: IMAGE (default matilda-quokka-1-vllm:<platform>), PORT (8000), GPUS (ROCm: HIP_VISIBLE_DEVICES list, CUDA: --gpus value),
#      ENGINE (podman or docker), HF_HOME (cache mounted for repo ids).
set -euo pipefail
PLATFORM=${1:?rocm or cuda}; MODEL=${2:?model path or repo id}; shift 2
ENGINE=${ENGINE:-podman}
IMAGE=${IMAGE:-matilda-quokka-1-vllm:$PLATFORM}
PORT=${PORT:-8000}
HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

args=(run --rm -it --name matilda-quokka-1 --ipc=host -p "$PORT:8000")
if [ -d "$MODEL" ]; then
  args+=(-v "$(realpath "$MODEL"):/model:ro"); MODEL_ARG=/model
else
  mkdir -p "$HF_HOME"; args+=(-v "$HF_HOME:/root/.cache/huggingface" -e HF_TOKEN); MODEL_ARG=$MODEL
fi
case $PLATFORM in
  rocm) args+=(--device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined)
        [ -n "${GPUS:-}" ] && args+=(-e HIP_VISIBLE_DEVICES="$GPUS") ;;
  cuda) if [ "$ENGINE" = podman ]; then args+=(--device "nvidia.com/gpu=${GPUS:-all}"); else args+=(--gpus "${GPUS:-all}"); fi ;;
  *) echo "platform must be rocm or cuda" >&2; exit 1 ;;
esac
exec "$ENGINE" "${args[@]}" "$IMAGE" --model "$MODEL_ARG" "$@"
