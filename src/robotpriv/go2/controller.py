from __future__ import annotations

import random
import time
from dataclasses import dataclass

from .interfaces import CameraPose, Go2Adapter, VelocityCommand


@dataclass
class SafetyConfig:
    min_clearance_m: float = 0.6
    turn_speed: float = 0.7


@dataclass
class CameraLimits:
    yaw_min: float = -1.1
    yaw_max: float = 1.1
    pitch_min: float = -0.5
    pitch_max: float = 0.5


class Go2Controller:
    def __init__(
        self,
        adapter: Go2Adapter,
        safety: SafetyConfig | None = None,
        camera_limits: CameraLimits | None = None,
    ) -> None:
        self.adapter = adapter
        self.safety = safety or SafetyConfig()
        self.camera_limits = camera_limits or CameraLimits()
        self.camera_pose = CameraPose(0.0, 0.0)

    def connect(self) -> None:
        self.adapter.connect()

    def close(self) -> None:
        self.adapter.close()

    def stand_up(self) -> None:
        self.adapter.stand_up()

    def stand_down(self) -> None:
        self.adapter.stand_down()

    def recovery_stand(self) -> None:
        self.adapter.recovery_stand()

    def balance_stand(self) -> None:
        self.adapter.balance_stand()

    def hello(self) -> None:
        self.adapter.hello()

    def walk(self, vx: float, vy: float = 0.0, vyaw: float = 0.0, duration_s: float = 1.0) -> None:
        self.adapter.set_velocity(VelocityCommand(vx=vx, vy=vy, vyaw=vyaw))
        time.sleep(max(duration_s, 0.0))
        self.adapter.stop()

    def safe_walk(self, vx: float, duration_s: float = 1.0) -> bool:
        distance = self.adapter.obstacle_distance_m()
        if distance is not None and distance < self.safety.min_clearance_m and vx > 0:
            self.adapter.stop()
            self.avoid_obstacle()
            return False
        self.walk(vx=vx, duration_s=duration_s)
        return True

    def avoid_obstacle(self) -> None:
        turn = random.choice([-1.0, 1.0]) * self.safety.turn_speed
        self.walk(vx=0.0, vyaw=turn, duration_s=0.8)

    def set_obstacle_avoidance(self, enabled: bool = True) -> None:
        self.adapter.set_obstacle_avoidance(enabled)

    def set_camera_pose(self, yaw: float, pitch: float) -> CameraPose:
        pose = CameraPose(
            yaw=max(self.camera_limits.yaw_min, min(self.camera_limits.yaw_max, yaw)),
            pitch=max(self.camera_limits.pitch_min, min(self.camera_limits.pitch_max, pitch)),
        )
        self.adapter.set_camera_pose(pose)
        self.camera_pose = pose
        return pose

    def move_camera_relative(self, dyaw: float = 0.0, dpitch: float = 0.0) -> CameraPose:
        return self.set_camera_pose(self.camera_pose.yaw + dyaw, self.camera_pose.pitch + dpitch)

    def grab_frame(self):
        return self.adapter.grab_frame()
