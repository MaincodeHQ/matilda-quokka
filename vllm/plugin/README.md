# matilda-quokka-vllm

A [vLLM](https://github.com/vllm-project/vllm) plugin that serves
[Matilda Quokka 1](https://huggingface.co/Maincode/Matilda-Quokka-1-40B), Maincode's 40B Retrofit Transformer.

The model is a stack of hybrid layers (Gated DeltaNet linear attention, with full attention every fourth layer) plus a
**Relay layer**: after layer `relay_after_layer` (set in the checkpoint's `config.json`) the residual stream x is
replaced by `W x + b`, computed in fp32. The plugin registers the architecture `QuokkaForCausalLM` and the config
`model_type` `quokka`, and reuses vLLM's existing hybrid-model implementation for everything else (kernels, recurrent-state handling, prefix caching, tensor and pipeline
parallelism).

## Install

```bash
pip install --no-deps ./plugin        # from a checkout of this folder
vllm serve Maincode/Matilda-Quokka-1-40B --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

`--no-deps` keeps your installed vLLM build untouched; the plugin has no other dependencies. vLLM discovers it through
the `vllm.general_plugins` entry point, so no code changes or `--trust-remote-code` are needed.

## Supported vLLM versions

| vLLM | Status |
|---|---|
| 0.23.x | Tested (ROCm, MI355X): greedy output identical to the reference deployment |
| 0.17 to 0.33 | Source-compatible (the upstream classes the plugin builds on are unchanged in the parts it uses); 0.29 run-tested on ROCm |
| 0.34 and later | Not supported: vLLM moved the upstream classes the plugin builds on to per-platform implementations; the plugin logs a warning |
| before 0.17 | vLLM lacks the upstream classes the plugin builds on |

## What the plugin does

- Registers `QuokkaConfig` for `model_type: quokka`. In memory it reports the `model_type` of the upstream text config it
  subclasses, so every vLLM code path that is selected by model type (MLP choice, kernel warm-up) behaves exactly as
  for the upstream hybrid model.
- Registers `QuokkaForCausalLM`: vLLM's existing text-only hybrid model with the Relay layer applied in the forward pass.
- Copies the config hook of the upstream hybrid architecture to the new architecture name. This is what keeps the linear-attention recurrent
  state in fp32 (`mamba_ssm_dtype: float32` in the model config); with a bf16 state the output drifts with context length.
- Drops the M-RoPE section fields from the config: with text-only input M-RoPE equals plain RoPE, and vLLM does the same
  for its other text-only hybrid models.

## Licence

Apache 2.0, see [LICENSE](LICENSE).
