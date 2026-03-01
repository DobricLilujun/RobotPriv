"""VLM-Video Integration Pipeline.

Connects the GO2 video stream with the VLM to enable visual understanding
and interactive Q&A about what the robot sees.
"""

import logging
import threading
import time
from typing import Optional

import numpy as np

from .robot.video import GO2Video
from .vlm.vlm_manager import VLMManager

logger = logging.getLogger(__name__)


class VLMVideoPipeline:
    """Integrates GO2 video stream with VLM for visual understanding."""

    def __init__(self, video: GO2Video, vlm: VLMManager):
        """Initialize the pipeline.

        Args:
            video: Initialized GO2Video instance.
            vlm: Initialized and activated VLMManager instance.
        """
        self._video = video
        self._vlm = vlm
        self._running = False
        self._auto_thread: Optional[threading.Thread] = None
        self._last_description: str = ""
        self._description_lock = threading.Lock()

    def describe_current_view(
        self, prompt: str = "Describe what you see in this image briefly."
    ) -> str:
        """Capture a frame and describe it using the VLM.

        Args:
            prompt: Text prompt for the VLM.

        Returns:
            VLM-generated description text.
        """
        frame = self._video.get_latest_frame()
        if frame is None:
            frame = self._video.capture_frame()
        if frame is None:
            return "Error: Could not capture a frame from the camera."

        description = self._vlm.describe_image(frame, prompt)
        with self._description_lock:
            self._last_description = description
        return description

    def ask_about_view(self, question: str) -> str:
        """Ask a question about the current camera view.

        Args:
            question: Natural language question.

        Returns:
            VLM-generated answer.
        """
        frame = self._video.get_latest_frame()
        if frame is None:
            frame = self._video.capture_frame()
        if frame is None:
            return "Error: Could not capture a frame from the camera."

        return self._vlm.query_image(frame, question)

    def start_auto_describe(self, interval: float = 5.0) -> None:
        """Start automatic periodic description of the scene.

        Args:
            interval: Seconds between descriptions.
        """
        if self._running:
            return
        self._running = True

        def _loop():
            while self._running:
                try:
                    desc = self.describe_current_view()
                    logger.info("Auto-description: %s", desc)
                except Exception:
                    logger.exception("Auto-describe error")
                time.sleep(interval)

        self._auto_thread = threading.Thread(
            target=_loop, daemon=True, name="vlm-auto-describe"
        )
        self._auto_thread.start()
        logger.info("Auto-describe started (interval=%.1fs)", interval)

    def stop_auto_describe(self) -> None:
        """Stop automatic description."""
        self._running = False
        if self._auto_thread:
            self._auto_thread.join(timeout=10.0)
            self._auto_thread = None
        logger.info("Auto-describe stopped")

    @property
    def last_description(self) -> str:
        with self._description_lock:
            return self._last_description
