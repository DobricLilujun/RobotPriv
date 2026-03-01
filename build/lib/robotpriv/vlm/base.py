from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class VisionLanguageModel(ABC):
    @abstractmethod
    def answer_about_frame(self, frame_bgr: np.ndarray, prompt: str) -> str:
        raise NotImplementedError
