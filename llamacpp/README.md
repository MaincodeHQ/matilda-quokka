# Matilda Quokka 1 with llama.cpp (GGUF)

Matilda Quokka 1 (`Maincode/Matilda-Quokka-1-40B`) is a Retrofit Transformer with one **Relay layer**, an F32 affine
map `x -> W x + b` on the residual stream. It takes text and images as input (the Quokka image tower) and answers in
text.

Stock llama.cpp cannot run it: nothing in a stock build applies the Relay layer. This folder carries a small patch that
adds the model to llama.cpp as its own architecture, `quokka`, reusing llama.cpp's existing hybrid-model implementation for
everything except the Relay layer.

## What the patch does

`patches/0001-quokka-architecture.patch`, made against llama.cpp tag `b13085`
(commit `aa16847d7c49c1094d076dc8e1cdd2413b485a98`, the llama.cpp that Ollama pins):

- **Converter** (`convert_hf_to_gguf.py`): registers `QuokkaForCausalLM` (and `QuokkaForConditionalGeneration`),
  writes `general.architecture = quokka`, the key `quokka.relay_after_layer` (from `relay_after_layer` in
  `config.json`) and the tensors `relay.weight` / `relay.bias`, always in F32. Every other tensor and key is written
  exactly as for the upstream hybrid architecture it builds on. The text conversion skips the image tower.
- **Image projector** (`convert_hf_to_gguf.py --mmproj`): converts the Quokka image tower (`model.image_tower.*`,
  `vision_config.model_type: "quokka_image_tower"`) into `Matilda-Quokka-1-40B-mmproj-F16.gguf`. llama.cpp's
  multimodal library (`tools/mtmd`) already supports this tower: the projector file uses its existing projector type
  `qwen3vl_merger` (an upstream identifier) and the image preprocessing that goes with it, and the converter also stores
  the processor's minimum image size. No runtime change is needed for images: the `quokka` architecture already uses
  the multi-section rotary positions that image tokens need.
- **Runtime**: a new architecture `quokka` that reuses llama.cpp's existing hybrid-model code (loader, graph, hybrid KV / recurrent
  memory, rope type); it loads the two Relay tensors and the graph adds `relay.weight x + relay.bias` to the stream after
  layer `relay_after_layer`.
- **Quantiser**: `relay.weight` is never quantised (it stays F32 in every GGUF; 100 MiB).

A GGUF with `general.architecture = quokka` is rejected by stock llama.cpp with
`unknown model architecture: 'quokka'`: it cannot silently run without the Relay layer.

## Quick start

```sh
./fetch-and-patch.sh llama.cpp              # pinned upstream + patch
./build.sh llama.cpp cpu                     # or: hip (GPU_TARGETS=gfx950 ...), cuda, vulkan
pip install -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt   # transformers 4.57 is fine
./convert.sh llama.cpp /path/to/Matilda-Quokka-1-40B ./gguf          # BF16, Q8_0, Q4_K_M and the image projector
# only the image projector: ./convert.sh llama.cpp /path/to/Matilda-Quokka-1-40B ./gguf mmproj

llama.cpp/build-cpu/bin/llama-server -m gguf/Matilda-Quokka-1-40B-Q4_K_M.gguf \
    --mmproj gguf/Matilda-Quokka-1-40B-mmproj-F16.gguf --jinja -c 32768 -ngl 999
```

`--jinja` makes llama-server use the chat template embedded in the GGUF: thinking is on by default
(`"chat_template_kwargs": {"enable_thinking": false}` turns it off), and tool calls are parsed into `tool_calls`.
Recommended sampling: temperature 1.0, top-p 0.95, top-k 20 (also stored in the GGUF as defaults). Without
`--mmproj` the server is text-only.

### Image input

With `--mmproj`, `/v1/chat/completions` accepts OpenAI-style `image_url` content parts (base64 `data:` URLs):

```sh
IMG=$(base64 -w0 photo.jpg)
cat > request.json <<EOF
{"messages": [{"role": "user", "content": [
   {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,$IMG"}},
   {"type": "text", "text": "Describe this image."}]}],
 "chat_template_kwargs": {"enable_thinking": false}}
EOF
curl -s http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d @request.json
# command line:
llama.cpp/build-cpu/bin/llama-mtmd-cli -m gguf/Matilda-Quokka-1-40B-Q4_K_M.gguf \
    --mmproj gguf/Matilda-Quokka-1-40B-mmproj-F16.gguf --jinja --image photo.jpg -p "Describe this image."
```

Images are resized the way the Transformers processor does it, with one token per 32 x 32 pixel block. llama.cpp caps
an image at 2,116 tokens by default (about 1,470 x 1,470 pixels); the Transformers processor allows up to 16,384. For
full-page documents and other large images pass `--image-max-tokens 4096` (or up to 16384), which costs more memory
and time per image.

### Container image

`Containerfile` (CPU) and `Containerfile.cuda` (NVIDIA) build `llama-server` from the pinned commit plus the patch:

```sh
podman build -t matilda-quokka-1-llama-server:cpu -f Containerfile .
podman run --rm -p 8080:8080 -v ./gguf:/models:ro matilda-quokka-1-llama-server:cpu \
    -m /models/Matilda-Quokka-1-40B-Q4_K_M.gguf --mmproj /models/Matilda-Quokka-1-40B-mmproj-F16.gguf --jinja -c 32768
# CUDA: podman build -f Containerfile.cuda --build-arg CUDA_ARCH=90 ...; run with --device nvidia.com/gpu=all and -ngl 999
```

The CPU image is built and tested. The CUDA image follows upstream's CUDA build but has not been built or run by us
(no NVIDIA hardware); the ROCm results below come from a native HIP build (`./build.sh llama.cpp hip`).

## Files, sizes and memory

| File | Size | Weights in memory | + 32k context | + 128k context |
|---|---|---|---|---|
| `Matilda-Quokka-1-40B-BF16.gguf` | 78.3 GB (72.9 GiB) | 72.9 GiB | ~77 GiB | ~86 GiB |
| `Matilda-Quokka-1-40B-Q8_0.gguf` | 41.6 GB (38.8 GiB) | 38.8 GiB | ~43 GiB | ~52 GiB |
| `Matilda-Quokka-1-40B-Q4_K_M.gguf` | 24.3 GB (22.7 GiB) | 22.7 GiB | ~27 GiB | ~36 GiB |
| `Matilda-Quokka-1-40B-mmproj-F16.gguf` (image tower) | 0.93 GB | 0.86 GiB | | |

Context memory is small for a 40B model because most layers keep a fixed-size state instead of a KV cache: 96 KiB per token at F16
(3 GiB at 32k, 12 GiB at 128k, 24 GiB at the full 262,144), plus a fixed 224 MiB of recurrent state per sequence and
about 0.5 GiB of compute buffers.

## Speed (one request, measured)

| Backend | File | Prefill (2k prompt) | Decode |
|---|---|---|---|
| ROCm, one AMD Instinct MI355X | BF16 | 3,674 tok/s | 31 tok/s |
| ROCm, one AMD Instinct MI355X | Q8_0 | 3,152 tok/s | 57 tok/s |
| ROCm, one AMD Instinct MI355X | Q4_K_M | 2,794 tok/s | 71 tok/s |
| CPU image, 16 threads | Q4_K_M | ~28 tok/s (22-token prompt) | ~9 tok/s |

## Correctness (see `test/`)

- **BF16 GGUF vs the reference implementation (vLLM, same weights, BF16)**, greedy, 5 chat prompts (3 with thinking
  off, 2 with thinking on), up to 256 tokens: 3 of 5 completions identical token for token; the other two first differ
  at a position where the reference's top two tokens have *exactly equal* log-probabilities (a tie in BF16 logits; the
  GGUF's own gap between the two is at most 0.11 nats). Forcing both onto the reference text and continuing, the BF16
  GGUF picks the reference's token at 700 of 705 positions, and all 5 differences are such exact ties. Mean |difference
  in log-probability| of the chosen token: 0.003.
- **Tokenizer**: llama.cpp token ids equal the Hugging Face tokenizer's on English, code, Devanagari, Thai, Chinese and
  Japanese, accented Latin, emoji, whitespace runs and chat control tokens (`test/tokenizer_check.py`). The converter
  selects llama.cpp's existing pre-tokenizer setting `qwen35` (an upstream identifier).
- **Quantised files**, same test: Q8_0 agrees at 699 / 705 positions (differences only where the reference margin is at
  most 0.125 nats), Q4_K_M at 680 / 705 (margins up to 1.1 nats). Wikitext-2 (40 x 512 tokens) against BF16:

  | File | Perplexity | PPL ratio to BF16 | Mean KL divergence | Same top token |
  |---|---|---|---|---|
  | BF16 | 5.208 | 1 | 0 | 100% |
  | Q8_0 | 5.210 | 1.0005 | 0.0005 | 98.4% |
  | Q4_K_M | 5.273 | 1.0125 | 0.0194 | 94.2% |

  Full statistics in `test/results/ppl_kld.txt`.
- **Image input**: answers from `llama-server` with the projector (Q4_K_M and Q8_0, ROCm) were compared with the
  reference implementation (vLLM, same weights) at temperature 0 on a photo, a chart, a document page, a diagram, a
  web-page screenshot and a scene-text crop: every image gets the same number of image tokens as in the reference
  (with `--image-max-tokens 16384` for the document page), and the answers are the same or close paraphrases
  (`test/results/image_compare_release.json`). Adding `--mmproj` does not change text-only answers.
- **Chat template through `llama-server --jinja`** (`/v1/chat/completions`): thinking off, thinking on (reasoning
  returned in `reasoning_content`), a tool call parsed into `tool_calls`, and the answer after the tool result: all pass
  on BF16 and Q8_0 (ROCm) and on Q4_K_M in the CPU image.

## Test scripts

- `test/greedy_compare.py`: greedy completions from identical prompt token ids on a vLLM server and llama-servers, with
  token-for-token comparison and teacher-forced agreement (`--resync`).
- `test/chat_api_test.py`: thinking on/off and tool calling through the OpenAI-compatible endpoint.
- `test/tokenizer_check.py`: llama.cpp tokenisation against the Hugging Face tokenizer (needs transformers >= 5.2).
- `test/bench_server.py`: prefill and decode speed of a running llama-server.
- `test/image_compare.py`: the same image and prompt sent to several OpenAI-compatible servers at temperature 0, answers
  compared with the first one.
- `test/results/`: recorded outputs.

## Upstreaming

The clean long-term path is to upstream the `quokka` architecture to llama.cpp (the patch is 14 files, ~125 lines,
almost all of it registering the new architecture name in the places that list the upstream hybrid architecture); after that, Ollama picks it up
when it moves its pinned llama.cpp past that commit. Until then, use this patch or the Ollama build in `../ollama`.

Licence: Apache 2.0 (model); llama.cpp is MIT.

## Changelog

- 2026-12-18: image input added (Quokka image tower): the patch converts the image tower to
  `Matilda-Quokka-1-40B-mmproj-F16.gguf`; `convert.sh` makes it, `build.sh` and the images include `llama-mtmd-cli`.
  The text GGUF files are unchanged.
