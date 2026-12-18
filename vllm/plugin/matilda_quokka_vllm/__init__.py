# Copyright 2026 Maincode
# SPDX-License-Identifier: Apache-2.0
"""vLLM plugin for Matilda Quokka 1: a hybrid causal LM (Gated DeltaNet linear attention, with full attention every
fourth layer) with a Relay layer, and an optional image tower for image input.

After layer `relay_after_layer` the full residual stream x becomes W x + b (fp32) and the next layer starts a
fresh residual. Weights: `model.relay.{weight,bias}`; image tower: `model.image_tower.*`.
"""
from __future__ import annotations

from contextlib import contextmanager
from itertools import islice

import torch
from torch import nn

import vllm.model_executor.models.qwen3_5 as q35
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import IsHybrid
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import WeightsMapper
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.qwen3_5 import Qwen3_5TextConfig, Qwen3_5VisionConfig

from .processing import QuokkaProcessor, register_processors

ARCH = "QuokkaForCausalLM"
MM_ARCH = "QuokkaForConditionalGeneration"
SUPPORTED_VLLM = "0.23 to 0.33"

logger = init_logger("vllm.plugins.matilda_quokka")


class QuokkaImageTowerConfig(Qwen3_5VisionConfig):
    model_type = "quokka_image_tower"


class QuokkaConfig(Qwen3_5TextConfig):
    model_type = "quokka"
    sub_configs = {"vision_config": QuokkaImageTowerConfig}

    def __init__(self, relay_after_layer: int | None = None, vision_config=None, image_token_id: int = 248056,
                 video_token_id: int = 248057, vision_start_token_id: int = 248053,
                 vision_end_token_id: int = 248054, **kwargs):
        kwargs.pop("model_type", None)
        super().__init__(**kwargs)
        self.relay_after_layer = relay_after_layer
        if isinstance(vision_config, dict):
            vision_config = QuokkaImageTowerConfig(**{k: v for k, v in vision_config.items() if k != "model_type"})
        self.vision_config = vision_config
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        rope = getattr(self, "rope_parameters", None)
        if vision_config is None and isinstance(rope, dict):
            # Text-only checkpoint: positions are 1-D, so M-RoPE reduces to plain RoPE (as vLLM does for text-only hybrids).
            rope.pop("mrope_section", None)
            rope.pop("mrope_interleaved", None)
        # vLLM selects the upstream code paths (MLP type, kernel warm-up, ...) by model_type: present the stock value.
        self.model_type = Qwen3_5TextConfig.model_type


@contextmanager
def _swap(module, name: str, value):
    # The upstream constructor builds the model body by module-global name; swapping lets us reuse it unchanged.
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


class RelayLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden, hidden, dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(hidden, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.addmm(self.bias, x.float(), self.weight.t()).to(x.dtype)


class QuokkaModel(q35.Qwen3_5Model):
    if not hasattr(q35.Qwen3_5Model, "_maybe_add_hidden_state"):  # vLLM < 0.23
        def _maybe_add_hidden_state(self, aux_hidden_states, layer_idx, hidden_states, residual):
            return aux_hidden_states

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        cfg = vllm_config.model_config.hf_text_config
        self.relay_after_layer = int(cfg.relay_after_layer)
        self.relay = RelayLayer(cfg.hidden_size)

    def forward(self, input_ids, positions, intermediate_tensors: IntermediateTensors | None = None,
                inputs_embeds: torch.Tensor | None = None):
        if get_pp_group().is_first_rank:
            hidden_states = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        # Called unconditionally: branching on it breaks the torch.compile graph.
        aux_hidden_states = self._maybe_add_hidden_state([], 0, hidden_states, residual)
        for layer_idx, layer in enumerate(islice(self.layers, self.start_layer, self.end_layer), start=self.start_layer):
            hidden_states, residual = layer(positions=positions, hidden_states=hidden_states, residual=residual)
            if layer_idx == self.relay_after_layer:
                stream = hidden_states if residual is None else hidden_states + residual
                hidden_states = self.relay(stream)
                residual = None
            self._maybe_add_hidden_state(aux_hidden_states, layer_idx + 1, hidden_states, residual)
        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": hidden_states, "residual": residual})
        hidden_states, _ = self.norm(hidden_states, residual)
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class QuokkaForCausalLM(q35.Qwen3_5ForCausalLM, IsHybrid):
    # vLLM < 0.29 keeps the hybrid-state hooks on the multimodal class only.
    if not hasattr(q35.Qwen3_5ForCausalLM, "get_mamba_state_shape_from_config"):
        _mm = q35.Qwen3_5ForConditionalGeneration
        get_mamba_state_dtype_from_config = classmethod(_mm.get_mamba_state_dtype_from_config.__func__)
        get_mamba_state_shape_from_config = classmethod(_mm.get_mamba_state_shape_from_config.__func__)
        get_mamba_state_copy_func = classmethod(_mm.get_mamba_state_copy_func.__func__)
        del _mm

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        with _swap(q35, "Qwen3_5Model", QuokkaModel):
            super().__init__(vllm_config=vllm_config, prefix=prefix)
        logger.info("Matilda Quokka 1: Relay layer after layer %d, recurrent state dtype %s",
                    self.model.relay_after_layer, vllm_config.cache_config.mamba_ssm_cache_dtype)


class QuokkaProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config(QuokkaConfig)

    def get_hf_processor(self, **kwargs: object) -> QuokkaProcessor:
        return self.ctx.get_hf_processor(QuokkaProcessor, use_fast=kwargs.pop("use_fast", True), **kwargs)

    def get_supported_mm_limits(self):
        return {"image": None}

    def get_mm_max_tokens_per_item(self, seq_len, mm_counts):
        return {"image": self.get_max_image_tokens()}


class QuokkaDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options=None):
        width, height = self.info.get_image_size_with_most_features()
        return {"image": self._get_dummy_images(width=width, height=height, num_images=mm_counts.get("image", 0),
                                                overrides=(mm_options or {}).get("image"))}


@MULTIMODAL_REGISTRY.register_processor(
    Qwen3VLMultiModalProcessor, info=QuokkaProcessingInfo, dummy_inputs=QuokkaDummyInputsBuilder
)
class QuokkaForConditionalGeneration(q35.Qwen3_5ForConditionalGeneration):
    # One flat checkpoint: the image tower under model.image_tower.*, the language model under model.* and lm_head.*.
    hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={
        "model.image_tower.": "visual.",
        "lm_head.": "language_model.lm_head.",
        "model.": "language_model.model.",
    })

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        if vllm_config.model_config.hf_config.vision_config is None:
            raise ValueError(f"{MM_ARCH} needs a vision_config in config.json")
        with _swap(q35, "Qwen3_5ForCausalLM", QuokkaForCausalLM):
            super().__init__(vllm_config=vllm_config, prefix=prefix)


def register() -> None:
    import vllm
    from vllm.model_executor.models.config import MODELS_CONFIG_MAP
    from vllm.model_executor.models.registry import ModelRegistry
    from vllm.transformers_utils.config import _CONFIG_REGISTRY

    _CONFIG_REGISTRY.setdefault(QuokkaConfig.model_type, QuokkaConfig)
    register_processors(QuokkaConfig)
    supported = ModelRegistry.get_supported_archs()
    for arch in (ARCH, MM_ARCH):
        if arch not in supported:
            ModelRegistry.register_model(arch, f"matilda_quokka_vllm:{arch}")
    # Config hooks are looked up by exact architecture name; the upstream hybrid hook sets the recurrent state to fp32.
    mm_hook = MODELS_CONFIG_MAP.get("Qwen3_5ForConditionalGeneration")
    hook = MODELS_CONFIG_MAP.get("Qwen3_5ForCausalLM") or mm_hook
    if hook is None:
        logger.warning("no upstream hybrid-model config hook in this vLLM: pass --mamba-ssm-cache-dtype float32")
    else:
        MODELS_CONFIG_MAP.setdefault(ARCH, hook)
        MODELS_CONFIG_MAP.setdefault(MM_ARCH, mm_hook or hook)
    major, minor = (int(x) for x in vllm.__version__.split(".")[:2])
    if not (0, 23) <= (major, minor) < (0, 34):
        logger.warning("matilda-quokka-vllm supports vLLM %s, found %s", SUPPORTED_VLLM, vllm.__version__)
