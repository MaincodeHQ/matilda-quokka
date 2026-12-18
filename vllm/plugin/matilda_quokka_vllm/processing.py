# Copyright 2026 Maincode
# SPDX-License-Identifier: Apache-2.0
# Local copies of the checkpoint's processor classes, so vLLM loads them without --trust-remote-code.
import transformers
from transformers import AutoImageProcessor
from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
from transformers.processing_utils import ProcessorMixin

if int(transformers.__version__.split(".")[0]) >= 5:  # the fast (torchvision) processor lost its "Fast" suffix in 5.0
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor as _ImageProcessor
else:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl_fast import Qwen2VLImageProcessorFast as _ImageProcessor


class QuokkaImageProcessor(_ImageProcessor):
    pass


class QuokkaProcessor(Qwen3VLProcessor):
    # Images only: no video processor.
    def __init__(self, image_processor=None, tokenizer=None, chat_template=None, **kwargs):
        self.image_token = getattr(tokenizer, "image_token", None) or "<|image_pad|>"
        self.video_token = getattr(tokenizer, "video_token", None) or "<|video_pad|>"
        self.vision_start_token = getattr(tokenizer, "vision_start_token", None) or "<|vision_start|>"
        self.vision_end_token = getattr(tokenizer, "vision_end_token", None) or "<|vision_end|>"
        self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
        self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        self.vision_start_token_id = tokenizer.convert_tokens_to_ids(self.vision_start_token)
        self.vision_end_token_id = tokenizer.convert_tokens_to_ids(self.vision_end_token)
        ProcessorMixin.__init__(self, image_processor, tokenizer, chat_template=chat_template)


def register_processors(config_class) -> None:
    try:
        AutoImageProcessor.register(config_class, fast_image_processor_class=QuokkaImageProcessor, exist_ok=True)
    except TypeError:  # transformers 4.x signature
        AutoImageProcessor.register(config_class, fast_image_processor_class=QuokkaImageProcessor)
