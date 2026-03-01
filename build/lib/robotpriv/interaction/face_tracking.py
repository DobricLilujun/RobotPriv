from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from robotpriv.go2.controller import Go2Controller


@dataclass
class FaceTrackingConfig:
    yaw_gain: float = 1.2
    pitch_gain: float = 1.0
    dead_zone: float = 0.08
    max_step: float = 0.12


class FaceTracker:
    def __init__(self, controller: Go2Controller, config: FaceTrackingConfig | None = None) -> None:
        self.controller = controller
        self.config = config or FaceTrackingConfig()
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(path)

    def update(self, frame_bgr: np.ndarray) -> bool:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if len(faces) == 0:
            return False

        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        cx = x + w / 2.0
        cy = y + h / 2.0
        frame_h, frame_w = frame_bgr.shape[:2]

        dx = (cx - frame_w / 2.0) / frame_w
        dy = (cy - frame_h / 2.0) / frame_h

        if abs(dx) < self.config.dead_zone:
            dx = 0.0
        if abs(dy) < self.config.dead_zone:
            dy = 0.0

        dyaw = float(max(min(-dx * self.config.yaw_gain, self.config.max_step), -self.config.max_step))
        dpitch = float(max(min(-dy * self.config.pitch_gain, self.config.max_step), -self.config.max_step))

        self.controller.move_camera_relative(dyaw=dyaw, dpitch=dpitch)
        return True
