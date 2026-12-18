"""SGLang support for Matilda Quokka 1: hybrid linear/full-attention layers with one Relay layer on the residual stream.

`pip install` this package next to SGLang. SGLang runs `register()` in every server process through the
`sglang.srt.plugins` entry point.
"""
import logging
import os

ARCH = "QuokkaForCausalLM"
# Checkpoints that include the image tower; SGLang serves them text only.
TEXT_ONLY_ARCH = "QuokkaForConditionalGeneration"
STOCK_ARCH = "Qwen3_5ForCausalLM"

logger = logging.getLogger(__name__)


def register() -> None:
    _register_config()
    _register_arch_name()
    # Spawned scheduler processes inherit this; SGLang imports the model class (model.py) from it.
    current = os.environ.get("SGLANG_EXTERNAL_MODEL_PACKAGE", "")
    if not current:
        os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = __name__
    elif current != __name__:
        logger.warning("SGLANG_EXTERNAL_MODEL_PACKAGE=%s is set; %s will not be found", current, ARCH)


def _register_config() -> None:
    from transformers import AutoConfig

    from sglang.srt.hf_transformers.common import _CONFIG_REGISTRY

    from .config import QuokkaConfig

    _CONFIG_REGISTRY[QuokkaConfig.model_type] = QuokkaConfig
    try:
        AutoConfig.register(QuokkaConfig.model_type, QuokkaConfig, exist_ok=True)
    except TypeError:
        AutoConfig.register(QuokkaConfig.model_type, QuokkaConfig)


def _register_arch_name() -> None:
    # SGLang chooses the prefix cache that also stores the GDN recurrent state by architecture name; without
    # this the plain radix cache would reuse prefixes whose recurrent state it never kept.
    from sglang.srt.arg_groups import overrides

    for name in ("_MAMBA_RADIX_CACHE_ARCHS", "_MAMBA_EXTRA_BUFFER_ARCHS"):
        archs = getattr(overrides, name, None)
        if archs is None or STOCK_ARCH not in archs:
            raise RuntimeError(f"this SGLang has no {name} entry for {STOCK_ARCH}; the plugin needs updating")
        setattr(overrides, name, frozenset(archs) | {ARCH, TEXT_ONLY_ARCH})
