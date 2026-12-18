"""Matilda Quokka 1 for SGLang: SGLang's existing hybrid layers plus the Relay layer after layer `relay_after_layer`.

After that layer the true residual stream (layer output + residual) is mapped x -> W x + b in fp32 (`relay.{weight,bias}`),
and the result re-enters the next layer as a fresh stream.
"""
import logging
from typing import Iterable, Optional, Tuple

import torch
from torch import nn

from sglang.srt.arg_groups import overrides
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.models import qwen3_5, qwen3_5_text

from . import ARCH

logger = logging.getLogger(__name__)


class RelayLayer(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden, hidden, dtype=torch.float32), requires_grad=False)
        self.bias = nn.Parameter(torch.empty(hidden, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.addmm(self.bias, x.float(), self.weight.t()).to(x.dtype)


class QuokkaModel(qwen3_5.Qwen3_5ForCausalLM):
    def __init__(self, config, quant_config: Optional[QuantizationConfig] = None, prefix: str = "", **kwargs):
        super().__init__(config=config, quant_config=quant_config, prefix=prefix, **kwargs)
        self.relay_after_layer = int(config.relay_after_layer)
        self.relay = RelayLayer(config.hidden_size)
        if self.start_layer <= self.relay_after_layer < self.end_layer:
            self.layers[self.relay_after_layer].register_forward_hook(self._relay, with_kwargs=True)
        logger.info("Relay layer after layer %d of %d (layers %d..%d on this stage)", self.relay_after_layer,
                    config.num_hidden_layers, self.start_layer, self.end_layer - 1)

    def _relay(self, module, args, kwargs, output):
        forward_batch = kwargs["forward_batch"]
        stream = residual_batch.fold(output, forward_batch)
        return residual_batch.set_written(self.relay(stream), forward_batch)


class QuokkaForCausalLM(qwen3_5_text.Qwen3_5ForCausalLM):
    body_cls = QuokkaModel

    def __init__(self, config, quant_config: Optional[QuantizationConfig] = None, prefix: str = ""):
        if ARCH not in overrides._MAMBA_RADIX_CACHE_ARCHS:
            raise RuntimeError("matilda_quokka_sglang.register() did not run; see the plugin errors in the log")
        # The upstream layers pick the dense MLP and the ROCm fused paths by this model_type.
        config.model_type = "qwen3_5_text"
        super().__init__(config, quant_config, prefix)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        def text_weights():
            for name, tensor in weights:
                if name.startswith(("model.visual.", "model.image_tower.", "mtp.")):
                    continue
                yield name.replace("model.language_model.", "model.", 1), tensor

        return super().load_weights(text_weights())


class QuokkaForConditionalGeneration(QuokkaForCausalLM):
    # The checkpoint's image tower is skipped: image input is not supported on SGLang yet.
    pass


EntryClass = [QuokkaForCausalLM, QuokkaForConditionalGeneration]
