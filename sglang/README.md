# Matilda Quokka 1 on SGLang

Matilda Quokka 1 is a 40B Retrofit Transformer: hybrid layers (Gated DeltaNet linear attention with a recurrent
state, and full attention every fourth layer) with one fp32 affine Relay layer on the residual stream after
layer `relay_after_layer`. Stock SGLang does not know the `quokka` model type; this folder adds it as a small
out-of-tree package. SGLang itself is not patched.

**Text only on SGLang.** The checkpoint also has an image tower (`QuokkaForConditionalGeneration`); this package loads
the language model and skips the tower's weights, so requests that contain images are rejected. For image input use
the [vLLM image or plugin](../vllm/). SGLang 1.0.0 switches its image handling on by architecture name in many places
(multimodal architecture list, processor registry, scheduler and cache settings), so adding the image tower needs
changes in SGLang itself or a much larger package; that is not done in this release.

## Contents

| Path | What it is |
|---|---|
| `plugin/` | Python package `matilda_quokka_sglang` (`pip install --no-deps ./plugin`) |
| `Containerfile` | SGLang CUDA image plus the package |
| `Containerfile.rocm` | SGLang ROCm image (AMD Instinct MI350X / MI355X) plus the package |
| `test/` | Test scripts and recorded results |

Requires SGLang 1.0.0. The package subclasses SGLang's existing hybrid-model classes and uses its 1.0 residual-stream API; other
releases may need changes.

## Quick start

Container (ROCm, MI350X / MI355X):

    podman build -t matilda-quokka-1-sglang:rocm -f Containerfile.rocm .
    podman run --device /dev/kfd --device /dev/dri --group-add keep-groups --security-opt seccomp=unconfined \
      --ipc=host -p 30000:30000 -v /path/to/Matilda-Quokka-1-40B:/model:ro matilda-quokka-1-sglang:rocm

Container (CUDA; written against the same SGLang release, not yet built or tested on NVIDIA hardware):

    podman build -t matilda-quokka-1-sglang -f Containerfile .
    podman run --gpus all --ipc=host -p 30000:30000 -v /path/to/Matilda-Quokka-1-40B:/model:ro matilda-quokka-1-sglang

Arguments after the image name replace the default `--tp-size 1 --context-length 131072`, for example
`--tp-size 2 --context-length 262144`. One 80 GB-class GPU does not hold the bf16 weights (about 78 GB) plus cache:
use `--tp-size 2` or more there.

Existing SGLang 1.0.0 install:

    pip install --no-deps ./plugin
    python -m sglang.launch_server --model-path Maincode/Matilda-Quokka-1-40B --served-model-name matilda-quokka-1 \
      --reasoning-parser qwen3 --tool-call-parser qwen3_coder --context-length 131072

`sglang serve` works the same way. SGLang finds the package through its `sglang.srt.plugins` entry point; no
environment variables or `--trust-remote-code` are needed. The package sets
`SGLANG_EXTERNAL_MODEL_PACKAGE=matilda_quokka_sglang` for the server's own processes, so do not point that variable at
another package.

Query it like any OpenAI-compatible server:

    curl http://localhost:30000/v1/chat/completions -H 'Content-Type: application/json' -d '{
      "model": "matilda-quokka-1", "messages": [{"role": "user", "content": "Hello"}],
      "temperature": 1.0, "top_p": 0.95, "top_k": 20}'

## Flags

| Flag | Why |
|---|---|
| `--reasoning-parser qwen3` | Thinking is on by default (the chat template opens `<think>`); this returns it as `reasoning_content`. Turn thinking off per request with `"chat_template_kwargs": {"enable_thinking": false}`. |
| `--tool-call-parser qwen3_coder` | The chat template uses the `<tool_call><function=...><parameter=...>` format. |
| `--context-length` | Up to 262144. |
| `--attention-backend triton` (ROCm) | Set in `Containerfile.rocm`; the configuration tested on MI355X. |
| `SGLANG_USE_AITER=0` (ROCm) | Set in `Containerfile.rocm`; the configuration tested on MI355X. |

Recommended sampling: temperature 1.0, top_p 0.95, top_k 20, up to 64000 new tokens.

The Containerfiles build SGLang's Rust radix-tree extension at image build time; a plain `pip install` of SGLang
builds it with `cargo` on the first server start (about a minute, needs network access).

## What the package does

- Registers the `quokka` model type with SGLang's config loader as a subclass of SGLang's existing hybrid text config, so SGLang
  treats the model as a hybrid model: it allocates the GDN recurrent-state pool, keeps that state in the dtype the
  checkpoint asks for (`mamba_ssm_dtype: float32`), and builds the upstream hybrid layers.
- Registers `QuokkaForCausalLM`: the upstream text-only causal LM class it builds on, with a backbone that applies the Relay layer.
  The checkpoint's architecture name `QuokkaForConditionalGeneration` maps to the same text-only class; the image tower's
  weights (`model.image_tower.*`) are not loaded.
  After layer `relay_after_layer` the full residual stream (layer output plus residual) is mapped to `W x + b` in fp32,
  cast back to bf16, and enters the next layer as a fresh stream. Weights load from the checkpoint as they are
  (`model.relay.{weight,bias}` for the Relay layer, the upstream parameter names for everything else).
- Adds both architecture names to the ones for which SGLang uses its hybrid prefix cache (the one that also keeps
  recurrent state), alongside the upstream hybrid architecture it builds on.

## Tests (`test/`)

| Script | What it checks |
|---|---|
| `run_image_rocm.sh` | Starts the built ROCm image on one GPU |
| `serve_rocm.sh` | Starts the stock SGLang ROCm image with the package installed at start (development) |
| `serve_vllm_ref.sh` | Starts a vLLM reference server on one GPU |
| `check_server.py` | Chat completion, thinking on and off, reasoning separation, tool call and tool result round trip |
| `tokenizer_check.py` | Server token ids for Latin, Devanagari, Thai and CJK text against a reference server |
| `greedy_compare.py` | Greedy continuations of four prompts on two servers |
| `margin_check.py` | Top-5 log-probs on both servers where two greedy outputs split |
| `teacher_forced.py` | Per-token log-prob agreement of the two servers on the same sequences |

Recorded results, MI355X, one GPU per server, SGLang 1.0.0 ROCm image built from `Containerfile.rocm`, against a
vLLM 0.23.0 reference serving the same weights (`test/results/`):

- `final_check_sglang.json`: chat, thinking on (reasoning in `reasoning_content`, answer in `content`), thinking off,
  tool call (`get_weather`, arguments parsed) and the follow-up answer from the tool result all pass.
- `final_greedy.json`: 3 of 4 prompts give identical greedy output (69, 185 and 12 tokens). The fourth splits at token
  104, where the top two candidates are tied to 1e-4 nats on both servers (`final_margin.json`).
- `final_teacher_forced.json`: mean absolute per-token log-prob difference 0.0064 nats over 439 tokens (max 0.11).
  For comparison, a stock hybrid model served the same way on both engines gives 0.0040 (max 0.08) over 359 tokens
  (`ctl_*.json`).
- `final_run.txt`, tokenizer: SGLang loads the tokenizer class declared in the checkpoint, upstream `Qwen3_5Tokenizer` (transformers 5.19.0 in the image). Latin
  and CJK text give the same ids as the reference; Devanagari and Thai do not, because the reference server
  (transformers 5.12.0) loaded the older upstream class `Qwen2Tokenizer`, which splits those scripts into more tokens (38 vs 27, 22 vs 11).
  The greedy and log-prob comparisons above use English prompts sent as token ids, so they are unaffected.

## Licence

Apache 2.0.

## Changelog

- 2026-12-18 (0.2.0): loads the checkpoint with the image tower (`QuokkaForConditionalGeneration`) as a text-only
  model; image input is not supported on SGLang yet.
