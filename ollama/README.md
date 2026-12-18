# Matilda Quokka 1 with Ollama

**Stock Ollama cannot run Matilda Quokka 1.** Ollama runs GGUF models with its bundled llama.cpp `llama-server`
(pinned to llama.cpp `b13085`), and stock llama.cpp does not know the `quokka` architecture: loading the GGUF stops with
`unknown model architecture: 'quokka'`. The model needs the llama.cpp patch in `../llamacpp`, which adds the Relay layer
(an F32 affine map on the residual stream) on top of llama.cpp's existing hybrid-model implementation.

Until the architecture is upstreamed to llama.cpp and Ollama moves its pinned llama.cpp past it, there are two ways:

1. **Build Ollama from source with the patch** (`build-ollama.sh`). Ollama's own build fetches llama.cpp and applies its
   compatibility patch; the script points that build at the pinned llama.cpp with our patch applied
   (`-DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP`). Nothing else in Ollama changes: there is no architecture allow-list for GGUF
   models in this Ollama version, and the model runs through Ollama's native llama-server chat path.
2. Run `llama-server` from `../llamacpp` directly (OpenAI-compatible API).

## Build and run (option 1)

Needs git, cmake >= 3.24, a C/C++ compiler, Go (the version in Ollama's `go.mod`, 1.26.x), and ROCm or CUDA for GPU
support.

```sh
./build-ollama.sh ./work                 # CPU only
./build-ollama.sh ./work rocm_v7_2       # AMD (set HIP_ARCHS, e.g. gfx950, to build for one GPU family)
./build-ollama.sh ./work cuda_v13        # NVIDIA

./work/ollama/ollama serve &
cp Modelfile /path/to/gguf/ && cd /path/to/gguf      # next to the Q4_K_M and mmproj GGUFs
/path/to/work/ollama/ollama create matilda-quokka-1 -f Modelfile
/path/to/work/ollama/ollama run matilda-quokka-1
```

The script pins Ollama commit `6c4c2f5299689ae20fda5a140368c459159185e8` (2026-12-13), whose `LLAMA_CPP_VERSION` is
`b13085`, the commit the patch is made against; it refuses to build if the pinned llama.cpp differs.

## Modelfile

- `FROM` the Q4_K_M GGUF (change it to Q8_0 or BF16 if memory allows; sizes in `../llamacpp/README.md`).
- A second `FROM` adds the image projector, `Matilda-Quokka-1-40B-mmproj-F16.gguf`: Ollama stores it as the model's
  projector layer, passes it to llama-server as `--mmproj`, and lists the `vision` capability. Images go in the
  `images` field of a message (`/api/chat`), or `ollama run matilda-quokka-1 "Describe this image: ./photo.jpg"`.
  Remove that line for a text-only model.
- No `TEMPLATE`: the chat template embedded in the GGUF is used (`ollama show` reports `template source
  gguf_chat_template`, capabilities `tools`, `thinking`, `completion`). Ollama's `think` switch is passed to the template
  as `enable_thinking`; tool calls come back as `tool_calls`.
- Parameters: temperature 1.0, top-p 0.95, top-k 20 (the recommended sampling), 32k context (`num_ctx`; the model
  supports 262,144, at 96 KiB of KV cache per token), stop on `<|im_end|>` and `<|endoftext|>`.

## Tested

Image input (2026-12-18), with the Ollama built by `build-ollama.sh ./work` (CPU only) and the Q4_K_M GGUF plus the
projector: `ollama create` with both `FROM` lines, `ollama show` (capabilities `tools`, `thinking`, `completion`,
`vision`; projector `clip`, 460.73M parameters), and `test/ollama_test.py` with `IMAGE=...` (think off, think on, tool
call, tool result and a question about a chart image): see `test/results/ollama_api_q4km_cpu_image.json`.

Text (2026-12-14):

With the Ollama built by `build-ollama.sh ... rocm_v7_2` on one AMD Instinct MI355X and the Q4_K_M GGUF
(`test/ollama_test.py`, recorded in `test/results/`):

- `ollama create` from the Modelfile, `ollama show`, `ollama ps` (100% GPU, 27 GB at 32k context).
- `/api/chat` with `think: false` (answer only), `think: true` (reasoning returned in `thinking`), a tool call
  (`get_weather` with `{"city": "Melbourne", "unit": "c"}`) and the follow-up answer from the tool result: all pass.
- Decode speed through `/api/generate`: 74 tok/s.

Not tested: CUDA Ollama builds, image input on the ROCm Ollama build, Ollama's container image (`Dockerfile`), macOS/Windows, and publishing to
the Ollama registry (stock Ollama clients pulling the model would not be able to run it).

## What would make it work in stock Ollama

1. Upstream the `quokka` architecture to llama.cpp (the patch in `../llamacpp/patches`: converter, a new architecture
   that reuses llama.cpp's existing hybrid-model code, the Relay step in the graph, F32 for the Relay tensor in the quantiser).
2. Wait for (or propose) an Ollama update of `LLAMA_CPP_VERSION` past that commit. No Ollama code change is needed for the
   model to load and chat; a renderer/parser entry would only be needed if Ollama should render prompts itself.

## Changelog

- 2026-12-18: image input added (Quokka image tower): the Modelfile also loads `Matilda-Quokka-1-40B-mmproj-F16.gguf`;
  `test/ollama_test.py` has an optional image case.
