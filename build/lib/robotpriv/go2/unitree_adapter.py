from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from .interfaces import CameraPose, VelocityCommand


@dataclass
class UnitreeConnectionConfig:
    network_interface: str = "eth0"
    camera_device: str | None = None


class UnitreeGo2EduAdapter:
    """Adapter over Unitree's official SDK2 Python APIs.

    API mapping is based on official examples in `unitree_sdk2_python`:
    - go2/sport/sport_client.py
    - go2/video/video_client.py
    - go2/obstacles_avoid/obstacles_avoid_move.py
    """

    def __init__(self, config: UnitreeConnectionConfig) -> None:
        self.config = config
        self._sport = None
        self._video = None
        self._obstacle = None
        self._camera_capture = None
        self._last_obstacle_distance = None
        self._obstacle_avoidance_enabled = False
        self._camera_pose = CameraPose(0.0, 0.0)

    def connect(self) -> None:
        # Lazy import so development on non-robot machines still works.
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import (
            ObstaclesAvoidClient,
        )
        from unitree_sdk2py.go2.sport.sport_client import SportClient
        from unitree_sdk2py.go2.video.video_client import VideoClient

        ChannelFactoryInitialize(0, self.config.network_interface)

        self._sport = SportClient()
        self._sport.SetTimeout(10.0)
        self._sport.Init()

        self._video = VideoClient()
        self._video.SetTimeout(3.0)
        self._video.Init()

        self._obstacle = ObstaclesAvoidClient()
        self._obstacle.SetTimeout(3.0)
        self._obstacle.Init()

        if self.config.camera_device:
            self._camera_capture = cv2.VideoCapture(self.config.camera_device)

    def close(self) -> None:
        self.stop()
        if self._camera_capture is not None:
            self._camera_capture.release()

    def set_velocity(self, cmd: VelocityCommand) -> None:
        if self._sport is None or self._obstacle is None:
            raise RuntimeError("GO2 not connected")

        # Unitree's official obstacle-avoidance motion sample uses
        # ObstaclesAvoidClient.Move with UseRemoteCommandFromApi(True).
        if self._obstacle_avoidance_enabled:
            self._obstacle.Move(cmd.vx, cmd.vy, cmd.vyaw)
            return
        self._sport.Move(cmd.vx, cmd.vy, cmd.vyaw)

    def stop(self) -> None:
        if self._obstacle_avoidance_enabled and self._obstacle is not None:
            self._obstacle.Move(0.0, 0.0, 0.0)
        if self._sport is not None:
            self._sport.StopMove()

    def stand_up(self) -> None:
        if self._sport is None:
            raise RuntimeError("GO2 not connected")
        self._sport.StandUp()

    def stand_down(self) -> None:
        if self._sport is None:
            raise RuntimeError("GO2 not connected")
        self._sport.StandDown()

    def recovery_stand(self) -> None:
        if self._sport is None:
            raise RuntimeError("GO2 not connected")
        self._sport.RecoveryStand()

    def balance_stand(self) -> None:
        if self._sport is None:
            raise RuntimeError("GO2 not connected")
        self._sport.BalanceStand()

    def hello(self) -> None:
        if self._sport is None:
            raise RuntimeError("GO2 not connected")
        self._sport.Hello()

    def set_obstacle_avoidance(self, enabled: bool) -> None:
        if self._obstacle is None:
            raise RuntimeError("GO2 not connected")
        self._obstacle.SwitchSet(bool(enabled))
        self._obstacle.UseRemoteCommandFromApi(bool(enabled))
        self._obstacle_avoidance_enabled = bool(enabled)

    def obstacle_distance_m(self) -> float | None:
        # SDK samples do not expose a single scalar distance helper.
        # Return last cached value if project integrates a topic subscriber.
        return self._last_obstacle_distance

    def set_camera_pose(self, pose: CameraPose) -> None:
        # GO2 EDU front camera is fixed. We emulate pan/tilt with body yaw
        # and slight attitude control from the sport service.
        if self._sport is None:
            raise RuntimeError("GO2 not connected")

        # Apply relative yaw through rotational movement.
        yaw_delta = pose.yaw - self._camera_pose.yaw
        if abs(yaw_delta) > 1e-3:
            self._sport.Move(0.0, 0.0, float(max(min(yaw_delta, 0.8), -0.8)))
            time.sleep(0.08)
            self._sport.StopMove()

        # Apply body pitch as a head-tilt approximation.
        self._sport.Euler(0.0, float(max(min(pose.pitch, 0.35), -0.35)), 0.0)
        self._camera_pose = pose

    def grab_frame(self) -> np.ndarray | None:
        if self._camera_capture is not None:
            ok, frame = self._camera_capture.read()
            return frame if ok else None

        if self._video is None:
            return None

        code, data = self._video.GetImageSample()
        if code != 0 or data is None:
            return None
        arr = np.frombuffer(bytes(data), dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
