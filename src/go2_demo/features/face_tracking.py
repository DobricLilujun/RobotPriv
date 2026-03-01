"""Feature 2: Face Tracking with Head Camera.

When the user says "look at me", the robot detects the largest/closest
face in the camera frame and adjusts its body orientation (Euler angles)
to track the face, keeping the person centered in the camera view.
"""

import logging
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from ..robot.motion import GO2Motion
from ..robot.video import GO2Video

logger = logging.getLogger(__name__)

# PID-style gains for smooth tracking
YAW_GAIN = 0.002      # rad per pixel offset in x
PITCH_GAIN = 0.002    # rad per pixel offset in y
MAX_YAW = 0.5         # max yaw angle (rad)
MAX_PITCH = 0.4       # max pitch angle (rad)
SMOOTHING = 0.3       # exponential smoothing factor (0=no change, 1=instant)
TRACKING_FPS = 10.0   # how often to update tracking


class FaceTrackingFeature:
    """Detects faces and tracks the largest one by adjusting body orientation.

    Uses OpenCV's Haar cascade for fast face detection and adjusts the
    robot's body pitch/yaw to keep the face centered in the frame.
    On the GO2, body Euler angle control effectively moves the "head"
    camera since the camera is mounted on the body.
    """

    def __init__(self, motion: GO2Motion, video: GO2Video):
        self._motion = motion
        self._video = video
        self._tracking = False
        self._thread: Optional[threading.Thread] = None
        self._current_yaw = 0.0
        self._current_pitch = 0.0

        # Load Haar cascade for face detection
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._face_cascade = cv2.CascadeClassifier(cascade_path)
        if self._face_cascade.empty():
            raise RuntimeError(f"Failed to load cascade from {cascade_path}")

    def detect_faces(self, frame: np.ndarray) -> list[Tuple[int, int, int, int]]:
        """Detect faces in the frame.

        Args:
            frame: BGR numpy array.

        Returns:
            List of (x, y, w, h) bounding boxes.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(60, 60),
            flags=cv2.CASCADE_SCALE_IMAGE,
        )
        if len(faces) == 0:
            return []
        return [tuple(f) for f in faces]

    def find_largest_face(
        self, frame: np.ndarray
    ) -> Optional[Tuple[int, int, int, int]]:
        """Find the largest face (assumed to be closest) in the frame.

        Returns:
            (x, y, w, h) of the largest face, or None if no face found.
        """
        faces = self.detect_faces(frame)
        if not faces:
            return None
        # Largest by area
        return max(faces, key=lambda f: f[2] * f[3])

    def compute_tracking_offset(
        self, face_bbox: Tuple[int, int, int, int], frame_shape: Tuple[int, ...]
    ) -> Tuple[float, float]:
        """Compute the pixel offset of the face center from the frame center.

        Returns:
            (offset_x, offset_y) in pixels. Positive x = face is right of center,
            positive y = face is below center.
        """
        x, y, w, h = face_bbox
        face_cx = x + w / 2
        face_cy = y + h / 2
        frame_cy, frame_cx = frame_shape[0] / 2, frame_shape[1] / 2

        offset_x = face_cx - frame_cx
        offset_y = face_cy - frame_cy
        return offset_x, offset_y

    def start_tracking(self) -> None:
        """Start face tracking. The robot will follow the largest face."""
        if self._tracking:
            logger.warning("Face tracking already running")
            return

        if not self._motion.is_standing:
            self._motion.stand_up()
            time.sleep(1.0)

        self._tracking = True
        self._current_yaw = 0.0
        self._current_pitch = 0.0
        self._thread = threading.Thread(
            target=self._tracking_loop, daemon=True, name="face-tracking"
        )
        self._thread.start()
        logger.info("Face tracking started")

    def stop_tracking(self) -> None:
        """Stop face tracking and reset head to center."""
        self._tracking = False
        if self._thread:
            self._thread.join(timeout=3.0)
            self._thread = None

        # Reset orientation to center
        self._motion.look_center()
        self._current_yaw = 0.0
        self._current_pitch = 0.0
        logger.info("Face tracking stopped, head reset to center")

    def _tracking_loop(self) -> None:
        """Main tracking loop: detect face, compute error, adjust orientation."""
        interval = 1.0 / TRACKING_FPS
        no_face_count = 0

        while self._tracking:
            frame = self._video.get_latest_frame()
            if frame is None:
                frame = self._video.capture_frame()
            if frame is None:
                time.sleep(interval)
                continue

            face = self.find_largest_face(frame)

            if face is None:
                no_face_count += 1
                if no_face_count > 30:
                    # No face for a while, slowly return to center
                    self._current_yaw *= 0.95
                    self._current_pitch *= 0.95
                    self._motion.set_euler(0.0, self._current_pitch, self._current_yaw)
                time.sleep(interval)
                continue

            no_face_count = 0
            offset_x, offset_y = self.compute_tracking_offset(face, frame.shape)

            # Compute desired angle adjustments
            # Face to the right -> robot should yaw right (negative yaw)
            target_yaw_delta = -offset_x * YAW_GAIN
            # Face below center -> robot should pitch down (negative pitch)
            target_pitch_delta = -offset_y * PITCH_GAIN

            # Apply smoothing
            self._current_yaw += SMOOTHING * target_yaw_delta
            self._current_pitch += SMOOTHING * target_pitch_delta

            # Clamp to safe limits
            self._current_yaw = max(-MAX_YAW, min(MAX_YAW, self._current_yaw))
            self._current_pitch = max(-MAX_PITCH, min(MAX_PITCH, self._current_pitch))

            # Apply the orientation
            self._motion.set_euler(0.0, self._current_pitch, self._current_yaw)

            time.sleep(interval)

    def annotate_frame(self, frame: np.ndarray) -> np.ndarray:
        """Draw face detection boxes on a frame for visualization.

        Args:
            frame: BGR numpy array (will be modified in-place).

        Returns:
            Annotated frame.
        """
        faces = self.detect_faces(frame)
        largest = self.find_largest_face(frame) if faces else None

        for (x, y, w, h) in faces:
            color = (0, 255, 0)  # Green for all faces
            thickness = 2
            if largest and (x, y, w, h) == largest:
                color = (0, 0, 255)  # Red for the tracked face
                thickness = 3
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)

        if largest:
            x, y, w, h = largest
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(
                frame, "TRACKING", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
            )

        return frame

    @property
    def is_tracking(self) -> bool:
        return self._tracking
