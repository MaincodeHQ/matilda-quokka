# Matilda Quokka 1 on vLLM

Serve [Maincode/Matilda-Quokka-1-40B](https://huggingface.co/Maincode/Matilda-Quokka-1-40B) with an OpenAI-compatible
API, reasoning parsing, tool calling and image input. Two ways:

1. **Container image** (`Containerfile.rocm` for AMD Instinct, `Containerfile.cuda` for NVIDIA): stock vLLM 0.23.0 plus
   the plugin and the right defaults.
2. **pip plugin** into your own vLLM (0.23 to 0.33): see [plugin/README.md](plugin/README.md).

| File | What it is |
|---|---|
| `plugin/` | `matilda-quokka-vllm`, the vLLM plugin |
| `LICENSE` | Apache 2.0, for everything in this folder |
| `Containerfile.rocm`, `Containerfile.cuda` | Images on `vllm/vllm-openai-rocm:v0.23.0` and `vllm/vllm-openai:v0.23.0` |
| `quokka-serve` | Image entrypoint: `vllm serve` with the image defaults first, your flags after (yours win) |
| `run.sh` | Quick-start wrapper for either image |
| `test/smoke_test.py` | End-to-end check of a running server (chat, reasoning, tool calls, greedy comparison, throughput) |
| `test/image_test.py` | Sends images to a running server, or to two servers to compare their answers |
| `test/tokenizer_nll.py` | Checks which tokenizer split the model expects |

## Quick start: AMD Instinct (ROCm)

```bash
podman build -f Containerfile.rocm -t matilda-quokka-1-vllm:rocm .
# one GPU, model from a local folder
./run.sh rocm /path/to/Matilda-Quokka-1-40B
# or straight from Hugging Face (HF_TOKEN is passed through if set)
./run.sh rocm Maincode/Matilda-Quokka-1-40B
```

The same thing without the wrapper:

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined \
  --ipc=host -p 8000:8000 -v /path/to/Matilda-Quokka-1-40B:/model:ro \
  matilda-quokka-1-vllm:rocm --model /model
```

## Quick start: NVIDIA (CUDA)

```bash
podman build -f Containerfile.cuda -t matilda-quokka-1-vllm:cuda .      # or docker build
./run.sh cuda Maincode/Matilda-Quokka-1-40B                             # ENGINE=docker for Docker
# two 80 GB GPUs:
GPUS=all ./run.sh cuda Maincode/Matilda-Quokka-1-40B --tensor-parallel-size 2
```

The CUDA image has been run on one NVIDIA H200 (141 GB); see "Tested hardware" below. Two-GPU serving is not tested yet.

## Quick start: pip plugin

```bash
pip install --no-deps ./plugin
vllm serve Maincode/Matilda-Quokka-1-40B --served-model-name Matilda-Quokka-1 --max-num-seqs 64 \
  --enable-prefix-caching --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
# on AMD Instinct add: VLLM_ROCM_USE_AITER=0 (env) and --attention-backend TRITON_ATTN --block-size 1024
```

## Flags the images set

Anything you pass after the image name overrides these. To start from plain `vllm serve`, run with
`-e QUOKKA_DEFAULT_ARGS=`.

| Flag | Images | Why |
|---|---|---|
| `--served-model-name Matilda-Quokka-1` | both | The model id clients send, independent of the path |
| `--max-num-seqs 64` | both | Concurrent sequences. Each one holds a fp32 recurrent state for each linear-attention layer (about 0.3 GB in total), so very large batches mostly cost memory. Raise it for throughput |
| `--enable-prefix-caching` | both | Reuses the prompt prefix across turns, which matters for multi-turn and agent use |
| `--reasoning-parser qwen3` | both | Moves the `<think>...</think>` part into `reasoning_content` |
| `--enable-auto-tool-choice --tool-call-parser qwen3_coder` | both | Returns tool calls as structured `tool_calls` (the chat template's XML tool-call format) |
| `VLLM_ROCM_USE_AITER=0` (env) | ROCm only | The AITER kernels in this vLLM release give wrong output for this hybrid model |
| `--attention-backend TRITON_ATTN` | ROCm only | Correct, and about 4.7x faster than `ROCM_ATTN` at long context |
| `--block-size 1024` | ROCm only | vLLM's automatic block size for this model (784) makes the ROCm attention kernel read past the last KV block |

Set by the plugin rather than by a flag: the linear-attention recurrent state is kept in fp32 (the model config says
`mamba_ssm_dtype: float32`; with a bf16 state the output drifts as the context grows). If you see a warning that the
config hook is missing, add `--mamba-ssm-cache-dtype float32`.

Not needed: `--trust-remote-code` (the plugin registers the config, model and image processor with vLLM; the
repository's remote code is for plain `transformers`).

Image input is on by default. Useful flags for it:

| Flag | What it does |
|---|---|
| `--language-model-only` | Text only: the image tower is not loaded and image parts are rejected. Text answers are the same either way |
| `--limit-mm-per-prompt '{"image": 4}'` | Maximum number of images per request |
| `--mm-processor-kwargs '{"size": {"shortest_edge": 65536, "longest_edge": 4194304}}'` | Pixel range images are resized into (defaults: 65,536 to 16,777,216 pixels). Each 32x32 pixel block becomes one token, so a smaller maximum means fewer tokens per image |

Video input is not supported.

## Example requests

```bash
# chat, thinking on (the default): the answer is in content, the reasoning in reasoning_content
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Matilda-Quokka-1",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}],
  "temperature": 1.0, "top_p": 0.95, "top_k": 20, "max_tokens": 32768}'

# thinking off
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Matilda-Quokka-1",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}],
  "chat_template_kwargs": {"enable_thinking": false}}'

# less reasoning: reasoning_effort is low, medium or xhigh (default)
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Matilda-Quokka-1", "reasoning_effort": "low",
  "messages": [{"role": "user", "content": "What is 17 * 23?"}]}'
```

Tool call, then the follow-up turn with the result (Python, `pip install openai`):

```python
from openai import OpenAI
import json

client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
tools = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
messages = [{"role": "user", "content": "What's the weather in Melbourne?"}]
sampling = dict(temperature=1.0, top_p=0.95, extra_body={"top_k": 20})

r = client.chat.completions.create(model="Matilda-Quokka-1", messages=messages, tools=tools, **sampling)
call = r.choices[0].message.tool_calls[0]
print(call.function.name, call.function.arguments)        # get_weather {"city": "Melbourne"}

messages += [r.choices[0].message.model_dump(exclude_none=True),
             {"role": "tool", "tool_call_id": call.id, "content": json.dumps({"temperature_c": 17, "condition": "light rain"})}]
r = client.chat.completions.create(model="Matilda-Quokka-1", messages=messages, tools=tools, **sampling)
print(r.choices[0].message.content)
```

## Image input

Send images as OpenAI-style `image_url` content parts, either as a URL the server can fetch or as a base64 data URL.

```bash
# image from a URL
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Matilda-Quokka-1",
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}},
    {"type": "text", "text": "What is in this picture?"}]}]}'

# local file as a base64 data URL
IMG=$(base64 -w0 photo.png)
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Matilda-Quokka-1",
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMG"'"}},
    {"type": "text", "text": "Read out the text in this image."}]}]}'
```

With the `openai` Python client, pass the same content list as the message `content`. An image of W x H pixels
(after resizing into the pixel range above) takes about W x H / 1024 prompt tokens.

## Sampling, context and memory

- Recommended sampling: `temperature 1.0`, `top_p 0.95`, `top_k 20` (also the repository's `generation_config.json`,
  which vLLM applies by default). Lower temperatures make long reasoning loops more likely. Allow long outputs: hard
  problems can use tens of thousands of reasoning tokens (`max_tokens` up to 64000).
- Context: 262,144 tokens (the default `--max-model-len`).
- Memory, measured on one AMD Instinct MI355X (288 GB) with the ROCm image defaults and image input off: weights take 72.9 GiB (the image tower adds about 0.9 GiB); at the default
  `--gpu-memory-utilization 0.92` vLLM reports 187.8 GiB of KV cache, 2,003,100 tokens, enough for 7.6 concurrent
  requests at the full 262,144-token context. One layer in four keeps a KV cache; the rest keep a fixed-size
  recurrent state per sequence.
- Smaller GPUs: the bf16 weights need about 73 GiB before any cache, so on 80 GB cards use
  `--tensor-parallel-size 2` (or more), and lower `--max-model-len` if the KV cache does not fit.
- Throughput on one MI355X (ROCm image, 1024 output tokens per request, thinking off): about 59 tokens/s for one
  stream, 1,050 to 1,120 tokens/s aggregate with 32 concurrent streams (two runs).

## Smoke test

```bash
python3 test/smoke_test.py --base-url http://localhost:8000
```

Checks `/v1/models`, reasoning separation, thinking off, `reasoning_effort`, a structured tool call and the follow-up
turn, greedy output (optionally against a reference file) and a short throughput run. A recorded MI355X run is in
`test/smoke_output.txt` (made with a pre-release checkpoint, so its greedy lines differ from the release weights).

## Tested hardware

| GPU | Image | One stream | 32 streams | Notes |
|---|---|---|---|---|
| 1x AMD Instinct MI355X | `Containerfile.rocm` | 59 tokens/s | about 1,100 tokens/s | |
| 1x NVIDIA H200 | `Containerfile.cuda` | 44 tokens/s | about 1,100 tokens/s | weights load in 9 s; full 262,144-token context fits |

The smoke test passes on both. Greedy output is the same on both for three of the five test prompts; the other two
split at a token where the two leading candidates are tied or within two bfloat16 rounding steps
(`test/greedy_reference.json` is the MI355X output).

## Not yet tested

- vLLM 0.34 and later (not supported, see the plugin README).
- Tensor parallelism, pipeline parallelism and speculative decoding: the plugin keeps vLLM's code paths for these, but
  this release was checked on a single GPU.
- Image input on NVIDIA GPUs: the CUDA image is built with the same plugin, but image input has only been run on MI355X.

## Changelog

- 2026-12-18: image input added (Quokka image tower). The plugin registers `QuokkaForConditionalGeneration`; text-only
  serving with `--language-model-only`.
