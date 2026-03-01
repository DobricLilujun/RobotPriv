from __future__ import annotations

from .base import VisionLanguageModel
from .smolvlm_gguf import SmolVlmGguf, SmolVlmGgufConfig
from .smolvlm_torch import SmolVlmTorch, SmolVlmTorchConfig


def build_vlm(
    backend: str,
    *,
    torch_model_id: str = "HuggingFaceTB/SmolVLM-Instruct",
    torch_device: str = "cpu",
    gguf_base_url: str = "http://127.0.0.1:8080/v1",
    gguf_model: str = "smolvlm",
) -> VisionLanguageModel:
    backend = backend.strip().lower()
    if backend == "torch":
        return SmolVlmTorch(
            SmolVlmTorchConfig(
                model_id=torch_model_id,
                device=torch_device,
            )
        )
    if backend == "gguf":
        return SmolVlmGguf(
            SmolVlmGgufConfig(
                base_url=gguf_base_url,
                model=gguf_model,
            )
        )
    raise ValueError(f"Unsupported VLM backend: {backend}")
