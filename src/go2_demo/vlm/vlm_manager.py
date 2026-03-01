"""VLM Manager - unified interface for switching between VLM backends."""

import logging
from enum import Enum
from typing import Optional

import numpy as np

from .base import VLMBackend
from .pytorch_backend import SmolVLMPyTorch
from .gguf_backend import SmolVLMGGUF

logger = logging.getLogger(__name__)


class BackendType(Enum):
    PYTORCH = "pytorch"
    GGUF = "gguf"


class VLMManager:
    """Manages VLM backends and provides a unified query interface.

    Allows switching between PyTorch (Transformers) and GGUF (llama-server)
    backends at runtime.
    """

    def __init__(self):
        self._backends: dict[BackendType, VLMBackend] = {}
        self._active: Optional[VLMBackend] = None
        self._active_type: Optional[BackendType] = None

    def register_pytorch(self, **kwargs) -> None:
        """Register the PyTorch SmolVLM backend.

        Args:
            **kwargs: Passed to SmolVLMPyTorch constructor.
        """
        self._backends[BackendType.PYTORCH] = SmolVLMPyTorch(**kwargs)
        logger.info("PyTorch backend registered")

    def register_gguf(self, **kwargs) -> None:
        """Register the GGUF llama-server backend.

        Args:
            **kwargs: Passed to SmolVLMGGUF constructor.
        """
        self._backends[BackendType.GGUF] = SmolVLMGGUF(**kwargs)
        logger.info("GGUF backend registered")

    def activate(self, backend_type: BackendType) -> None:
        """Load and activate a specific backend.

        If another backend is currently active, it will be unloaded first.

        Args:
            backend_type: Which backend to activate.
        """
        if backend_type not in self._backends:
            raise ValueError(
                f"Backend {backend_type.value} not registered. "
                f"Call register_{backend_type.value}() first."
            )

        # Unload current backend if switching
        if self._active is not None and self._active_type != backend_type:
            logger.info("Unloading current backend: %s", self._active_type.value)
            self._active.unload()

        backend = self._backends[backend_type]
        if not backend.is_loaded():
            backend.load()

        self._active = backend
        self._active_type = backend_type
        logger.info("Active VLM backend: %s", backend_type.value)

    def describe_image(
        self, image: np.ndarray, prompt: str = "Describe what you see."
    ) -> str:
        """Describe an image using the active VLM backend."""
        if self._active is None:
            raise RuntimeError("No active VLM backend. Call activate() first.")
        return self._active.describe_image(image, prompt)

    def query_image(self, image: np.ndarray, question: str) -> str:
        """Answer a question about an image using the active VLM backend."""
        if self._active is None:
            raise RuntimeError("No active VLM backend. Call activate() first.")
        return self._active.query_image(image, question)

    def shutdown(self) -> None:
        """Unload all backends."""
        for btype, backend in self._backends.items():
            if backend.is_loaded():
                backend.unload()
                logger.info("Unloaded backend: %s", btype.value)
        self._active = None
        self._active_type = None

    @property
    def active_backend_type(self) -> Optional[BackendType]:
        return self._active_type

    @property
    def is_ready(self) -> bool:
        return self._active is not None and self._active.is_loaded()
