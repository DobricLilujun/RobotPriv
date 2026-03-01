from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .base import VisionLanguageModel


@dataclass
class SmolVlmTorchConfig:
    model_id: str = "HuggingFaceTB/SmolVLM-Instruct"
    max_new_tokens: int = 96
    device: str = "cpu"
    torch_dtype: str = "auto"


class SmolVlmTorch(VisionLanguageModel):
    def __init__(self, config: SmolVlmTorchConfig | None = None) -> None:
        self.config = config or SmolVlmTorchConfig()

        try:
            from transformers import AutoModelForVision2Seq, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "Torch VLM backend requires `transformers` and `torch`. "
                "Install with: pip install -e '.[torch-vlm]'"
            ) from exc

        torch_dtype = None
        if self.config.torch_dtype != "auto":
            import torch

            torch_dtype = getattr(torch, self.config.torch_dtype)

        self.processor = AutoProcessor.from_pretrained(self.config.model_id)
        self.model = AutoModelForVision2Seq.from_pretrained(
            self.config.model_id,
            torch_dtype=torch_dtype,
        )
        self.model.to(self.config.device)
        self.model.eval()

    def answer_about_frame(self, frame_bgr: np.ndarray, prompt: str) -> str:
        import torch

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt},
                ],
            }
        ]

        prompt_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.processor(text=prompt_text, images=[image], return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=self.config.max_new_tokens)

        # Return generated continuation only.
        prompt_len = inputs["input_ids"].shape[-1]
        generated = output_ids[:, prompt_len:]
        text = self.processor.batch_decode(generated, skip_special_tokens=True)[0]
        return text.strip()
