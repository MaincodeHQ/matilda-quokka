# Matilda Quokka 1: serving support

Code for running [Maincode/Matilda-Quokka-1-40B](https://huggingface.co/Maincode/Matilda-Quokka-1-40B), a 40B
open-weights reasoning model, in the common serving engines. Quokka is a Retrofit Transformer with one extra layer (the
Relay), so stock builds of these engines do not load it yet. Each folder here adds the support for one engine.

| Folder | Engine | What it adds | Tested on |
|---|---|---|---|
| [`vllm/`](vllm/) | vLLM 0.23 to 0.33 | `matilda-quokka-vllm` plugin (text and image input), container recipes for AMD and NVIDIA | MI355X, H200 (image input: MI355X) |
| [`sglang/`](sglang/) | SGLang 1.0.0 | `matilda-quokka-sglang` package (text only), container recipes | MI355X |
| [`llamacpp/`](llamacpp/) | llama.cpp `b13085` | patch adding the `quokka` architecture, GGUF conversion and the image projector (text and image input), `llama-server` images | CPU, MI355X |
| [`ollama/`](ollama/) | Ollama (source build) | build script against the patched llama.cpp, Modelfile (text and image input) | MI355X (image input: CPU) |

With Transformers the model needs none of this: load it with `trust_remote_code=True` as the model card shows.

## Install a plugin

```bash
# vLLM
pip install --no-deps "matilda-quokka-vllm @ git+https://github.com/MaincodeHQ/matilda-quokka#subdirectory=vllm/plugin"

# SGLang
pip install --no-deps "matilda-quokka-sglang @ git+https://github.com/MaincodeHQ/matilda-quokka#subdirectory=sglang/plugin"
```

Then start the engine as its README describes. For vLLM:

```bash
vllm serve Maincode/Matilda-Quokka-1-40B --served-model-name Matilda-Quokka-1 \
  --enable-prefix-caching --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Image input is on by default in vLLM: send OpenAI-style `image_url` content parts (examples in
[`vllm/README.md`](vllm/README.md#image-input)). Add `--language-model-only` to serve text only.

The weights take about 73 GiB in bfloat16: one 141 GB or larger GPU, or two 80 GB GPUs with
`--tensor-parallel-size 2` (two-GPU serving is not tested yet).

## GGUF

Quantised files are in [Maincode/Matilda-Quokka-1-40B-GGUF](https://huggingface.co/Maincode/Matilda-Quokka-1-40B-GGUF).
They need llama.cpp built with the patch in [`llamacpp/patches/`](llamacpp/patches/). Stock llama.cpp, Ollama and
LM Studio stop with `unknown model architecture: 'quokka'`. For image input add the projector file:
`llama-server -m Matilda-Quokka-1-40B-Q4_K_M.gguf --mmproj Matilda-Quokka-1-40B-mmproj-F16.gguf --jinja` (examples in
[`llamacpp/README.md`](llamacpp/README.md#image-input)).

## Recorded results

The `test/results/` folders hold the outputs of our own runs. Most were made with a pre-release checkpoint; the
functional checks carry over, but greedy token sequences differ from the release weights. `vllm/test/greedy_reference.json`
is from the release weights.

## Licence

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The llama.cpp patch applies to MIT-licensed code.

## Changelog

- 2026-12-18: image input added to the vLLM plugin and images (Quokka image tower); SGLang loads the new checkpoint as text only.
- 2026-12-18: image input added to llama.cpp and Ollama (projector file `Matilda-Quokka-1-40B-mmproj-F16.gguf`).
