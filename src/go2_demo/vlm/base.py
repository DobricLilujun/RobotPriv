"""Abstract base class for VLM backends."""

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class VLMBackend(ABC):
    """Abstract interface for Vision-Language Model backends."""

    @abstractmethod
    def load(self) -> None:
        """Load the model into memory."""
        ...

    @abstractmethod
    def describe_image(
        self, image: np.ndarray, prompt: str = "Describe what you see."
    ) -> str:
        """Generate a text description of the given image.

        Args:
            image: BGR numpy array (OpenCV format).
            prompt: Text prompt to guide the description.

        Returns:
            Generated text response.
        """
        ...

    @abstractmethod
    def query_image(self, image: np.ndarray, question: str) -> str:
        """Answer a question about the given image.

        Args:
            image: BGR numpy array (OpenCV format).
            question: Natural language question about the image.

        Returns:
            Generated answer text.
        """
        ...

    @abstractmethod
    def is_loaded(self) -> bool:
        """Check if the model is loaded and ready."""
        ...

    @abstractmethod
    def unload(self) -> None:
        """Unload model from memory."""
        ...
