from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image

from .base import VisionLanguageModel


@dataclass
class SmolVlmGgufConfig:
    base_url: str = "http://127.0.0.1:8080/v1"
    model: str = "smolvlm"
    max_tokens: int = 96


class SmolVlmGguf(VisionLanguageModel):
    """Use llama-server's OpenAI-compatible endpoint for GGUF inference."""

    def __init__(self, config: SmolVlmGgufConfig | None = None) -> None:
        self.config = config or SmolVlmGgufConfig()
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "GGUF VLM backend requires the OpenAI client package. "
                "Install with: pip install -e '.[gguf-vlm]'"
            ) from exc

        self.client = OpenAI(base_url=self.config.base_url, api_key="dummy")

    def answer_about_frame(self, frame_bgr: np.ndarray, prompt: str) -> str:
        image_url = self._to_data_url(frame_bgr)
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}},
                    ],
                }
            ],
            max_tokens=self.config.max_tokens,
        )
        return response.choices[0].message.content.strip()

    @staticmethod
    def _to_data_url(frame_bgr: np.ndarray) -> str:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        buf = BytesIO()
        image.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
