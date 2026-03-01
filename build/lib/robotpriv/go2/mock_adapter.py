from __future__ import annotations

import random
import time
from dataclasses import dataclass

import cv2
import numpy as np

from .interfaces import CameraPose, VelocityCommand


@dataclass
class MockConfig:
    video_source: str | int | None = None


class MockGo2Adapter:
    """Local-development adapter when hardware is unavailable."""

    def __init__(self, config: MockConfig | None = None) -> None:
        self.config = config or MockConfig()
        self._capture = None
        self._camera_pose = CameraPose()
        self._obstacle_avoidance = False

    def connect(self) -> None:
        if self.config.video_source is None:
            self._capture = None
            return
        self._capture = cv2.VideoCapture(self.config.video_source)

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()

    def set_velocity(self, cmd: VelocityCommand) -> None:
        print(f"[MOCK GO2] move vx={cmd.vx:.2f} vy={cmd.vy:.2f} vyaw={cmd.vyaw:.2f}")

    def stop(self) -> None:
        print("[MOCK GO2] stop")

    def stand_up(self) -> None:
        print("[MOCK GO2] stand_up")

    def stand_down(self) -> None:
        print("[MOCK GO2] stand_down")

    def recovery_stand(self) -> None:
        print("[MOCK GO2] recovery_stand")

    def balance_stand(self) -> None:
        print("[MOCK GO2] balance_stand")

    def hello(self) -> None:
        print("[MOCK GO2] hello motion")

    def set_obstacle_avoidance(self, enabled: bool) -> None:
        self._obstacle_avoidance = enabled
        print(f"[MOCK GO2] obstacle_avoidance={enabled}")

    def obstacle_distance_m(self) -> float | None:
        if not self._obstacle_avoidance:
            return None
        # Simulated dynamic obstacle distance.
        return random.uniform(0.25, 2.5)

    def set_camera_pose(self, pose: CameraPose) -> None:
        self._camera_pose = pose
        print(f"[MOCK GO2] camera yaw={pose.yaw:.2f} pitch={pose.pitch:.2f}")
        time.sleep(0.02)

    def grab_frame(self) -> np.ndarray | None:
        if self._capture is None:
            return None
        ok, frame = self._capture.read()
        if not ok:
            return None
        return frame
