from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class VelocityCommand:
    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0


@dataclass
class CameraPose:
    yaw: float = 0.0
    pitch: float = 0.0


class Go2Adapter(Protocol):
    """Minimal robot-side interface required by demos."""

    def connect(self) -> None:
        ...

    def close(self) -> None:
        ...

    def set_velocity(self, cmd: VelocityCommand) -> None:
        ...

    def stop(self) -> None:
        ...

    def stand_up(self) -> None:
        ...

    def stand_down(self) -> None:
        ...

    def recovery_stand(self) -> None:
        ...

    def balance_stand(self) -> None:
        ...

    def hello(self) -> None:
        ...

    def set_obstacle_avoidance(self, enabled: bool) -> None:
        ...

    def obstacle_distance_m(self) -> float | None:
        ...

    def set_camera_pose(self, pose: CameraPose) -> None:
        ...

    def grab_frame(self) -> np.ndarray | None:
        ...
