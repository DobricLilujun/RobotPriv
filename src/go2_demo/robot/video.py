"""GO2 Video Streaming.

Wraps the VideoClient to provide frame capture from the GO2 front camera.
"""

import logging
import threading
import time
from typing import Callable, Optional

import cv2
import numpy as np

from unitree_sdk2py.go2.video.video_client import VideoClient

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 3.0


class GO2Video:
    """Video stream interface for the GO2 front camera."""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT):
        self._client: Optional[VideoClient] = None
        self._timeout = timeout
        self._streaming = False
        self._stream_thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_lock = threading.Lock()
        self._frame_callbacks: list[Callable[[np.ndarray], None]] = []

    def init(self) -> None:
        """Initialize the video client."""
        self._client = VideoClient()
        self._client.SetTimeout(self._timeout)
        self._client.Init()
        logger.info("VideoClient initialized")

    def _ensure_init(self) -> VideoClient:
        if self._client is None:
            raise RuntimeError("Video not initialized. Call init() first.")
        return self._client

    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame from the front camera.

        Returns:
            BGR numpy array of the frame, or None on error.
        """
        client = self._ensure_init()
        code, data = client.GetImageSample()
        if code != 0:
            logger.error("Failed to capture frame, code: %d", code)
            return None

        image_data = np.frombuffer(bytes(data), dtype=np.uint8)
        frame = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
        return frame

    def register_callback(self, callback: Callable[[np.ndarray], None]) -> None:
        """Register a callback to be called with each new frame.

        Args:
            callback: Function that takes a BGR numpy array.
        """
        self._frame_callbacks.append(callback)

    def start_stream(self, fps_target: float = 15.0) -> None:
        """Start continuous video streaming in a background thread.

        Args:
            fps_target: Target frames per second.
        """
        if self._streaming:
            logger.warning("Stream already running")
            return

        self._streaming = True
        interval = 1.0 / fps_target

        def _stream_loop():
            while self._streaming:
                frame = self.capture_frame()
                if frame is not None:
                    with self._frame_lock:
                        self._latest_frame = frame
                    for cb in self._frame_callbacks:
                        try:
                            cb(frame)
                        except Exception:
                            logger.exception("Frame callback error")
                time.sleep(interval)

        self._stream_thread = threading.Thread(
            target=_stream_loop, daemon=True, name="go2-video-stream"
        )
        self._stream_thread.start()
        logger.info("Video stream started (target %.1f fps)", fps_target)

    def stop_stream(self) -> None:
        """Stop the video stream."""
        self._streaming = False
        if self._stream_thread is not None:
            self._stream_thread.join(timeout=3.0)
            self._stream_thread = None
        logger.info("Video stream stopped")

    def get_latest_frame(self) -> Optional[np.ndarray]:
        """Get the most recent frame captured by the stream.

        Returns:
            BGR numpy array or None if no frame available.
        """
        with self._frame_lock:
            if self._latest_frame is not None:
                return self._latest_frame.copy()
        return None

    @property
    def is_streaming(self) -> bool:
        return self._streaming

    def show_live(self, window_name: str = "GO2 Camera") -> None:
        """Display a live video window (blocking). Press ESC to exit."""
        self._ensure_init()
        logger.info("Showing live video feed. Press ESC to exit.")
        while True:
            frame = self.capture_frame()
            if frame is None:
                logger.error("Lost video feed")
                break
            cv2.imshow(window_name, frame)
            if cv2.waitKey(20) == 27:  # ESC
                break
        cv2.destroyWindow(window_name)
