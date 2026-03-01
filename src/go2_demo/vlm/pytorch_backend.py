"""PyTorch-based SmolVLM backend using HuggingFace Transformers."""

import io
import logging
from typing import Optional

import cv2
import numpy as np

from .base import VLMBackend

logger = logging.getLogger(__name__)

DEFAULT_MODEL_500M = "HuggingFaceTB/SmolVLM-500M-Instruct"
DEFAULT_MODEL_2B = "HuggingFaceTB/SmolVLM-Instruct"


class SmolVLMPyTorch(VLMBackend):
    """SmolVLM backend using PyTorch and HuggingFace Transformers.

    Supports both SmolVLM-500M-Instruct and SmolVLM-Instruct (2B).
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_500M,
        device: Optional[str] = None,
        max_new_tokens: int = 256,
        use_flash_attention: bool = True,
    ):
        self._model_name = model_name
        self._max_new_tokens = max_new_tokens
        self._use_flash_attn = use_flash_attention
        self._model = None
        self._processor = None

        # Determine device
        if device is not None:
            self._device = device
        else:
            import torch
            self._device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        """Load the SmolVLM model and processor."""
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq

        logger.info("Loading SmolVLM model: %s on %s", self._model_name, self._device)

        self._processor = AutoProcessor.from_pretrained(self._model_name)

        attn_impl = (
            "flash_attention_2"
            if self._use_flash_attn and self._device == "cuda"
            else "eager"
        )

        self._model = AutoModelForVision2Seq.from_pretrained(
            self._model_name,
            torch_dtype=torch.bfloat16,
            _attn_implementation=attn_impl,
        ).to(self._device)

        self._model.eval()
        logger.info("SmolVLM model loaded successfully")

    def _frame_to_pil(self, image: np.ndarray):
        """Convert a BGR numpy array to a PIL Image."""
        from PIL import Image

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)

    def _generate(self, image: np.ndarray, text_prompt: str) -> str:
        """Run inference on an image with a text prompt."""
        import torch

        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load() first.")

        pil_image = self._frame_to_pil(image)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": text_prompt},
                ],
            }
        ]

        prompt = self._processor.apply_chat_template(
            messages, add_generation_prompt=True
        )
        inputs = self._processor(
            text=prompt, images=[pil_image], return_tensors="pt"
        )
        inputs = inputs.to(self._device)

        with torch.no_grad():
            generated_ids = self._model.generate(
                **inputs, max_new_tokens=self._max_new_tokens
            )

        # Decode only the generated tokens (skip the input)
        input_len = inputs["input_ids"].shape[1]
        output_ids = generated_ids[0][input_len:]
        text = self._processor.decode(output_ids, skip_special_tokens=True)
        return text.strip()

    def describe_image(
        self, image: np.ndarray, prompt: str = "Describe what you see."
    ) -> str:
        return self._generate(image, prompt)

    def query_image(self, image: np.ndarray, question: str) -> str:
        return self._generate(image, question)

    def is_loaded(self) -> bool:
        return self._model is not None and self._processor is not None

    def unload(self) -> None:
        import torch

        del self._model
        del self._processor
        self._model = None
        self._processor = None
        if self._device == "cuda":
            torch.cuda.empty_cache()
        logger.info("SmolVLM model unloaded")
