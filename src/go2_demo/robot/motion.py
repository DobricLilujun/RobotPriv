"""GO2 Robot Motion Control.

Wraps the SportClient to provide clean, high-level motion commands
for the Unitree GO2 robot.

API compatibility notes (unitree_sdk2py):
  - Move() uses _CallNoReply internally, so it does NOT return a status code.
  - Most other commands (StandUp, StandDown, etc.) use _Call and return int.
  - Gait selection uses named methods: StaticWalk(), TrotRun(), ClassicWalk(),
    FreeWalk(), EconomicGait().
  - Euler(roll, pitch, yaw) sets body attitude (used for camera orientation).
  - BalanceStand() holds a neutral standing posture.
  - StopMove() sends an explicit stop (different from Move(0,0,0)).
"""

import time
import logging
from typing import Optional

from unitree_sdk2py.go2.sport.sport_client import SportClient

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 5.0


class GO2Motion:
    """High-level motion control interface for the GO2 robot."""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT):
        self._client: Optional[SportClient] = None
        self._timeout = timeout
        self._standing = False

    def init(self) -> None:
        """Initialize the sport client. Must be called after GO2Connection.connect()."""
        self._client = SportClient()
        self._client.SetTimeout(self._timeout)
        self._client.Init()
        logger.info("SportClient initialized")

    def _ensure_init(self) -> SportClient:
        if self._client is None:
            raise RuntimeError("Motion not initialized. Call init() first.")
        return self._client

    # === Basic Posture ===

    def stand_up(self) -> int:
        """Command the robot to stand up. Returns status code (0=success)."""
        client = self._ensure_init()
        code = client.StandUp()
        if code == 0:
            self._standing = True
            logger.info("Robot standing up")
        else:
            logger.error("StandUp failed with code: %d", code)
        return code

    def stand_down(self) -> int:
        """Command the robot to lie down."""
        client = self._ensure_init()
        code = client.StandDown()
        if code == 0:
            self._standing = False
            logger.info("Robot standing down")
        else:
            logger.error("StandDown failed with code: %d", code)
        return code

    def balance_stand(self) -> int:
        """Hold a balanced standing posture."""
        client = self._ensure_init()
        code = client.BalanceStand()
        if code == 0:
            self._standing = True
        logger.info("BalanceStand sent, code: %d", code)
        return code

    def sit(self) -> int:
        """Command the robot to sit."""
        client = self._ensure_init()
        code = client.Sit()
        logger.info("Sit command sent, code: %d", code)
        return code

    def rise_sit(self) -> int:
        """Rise from sit position."""
        client = self._ensure_init()
        code = client.RiseSit()
        if code == 0:
            self._standing = True
        logger.info("RiseSit command sent, code: %d", code)
        return code

    def damp(self) -> int:
        """Enter damping mode (motors off, robot collapses safely)."""
        client = self._ensure_init()
        code = client.Damp()
        self._standing = False
        logger.info("Damp command sent, code: %d", code)
        return code

    def recovery_stand(self) -> int:
        """Recovery stand from fallen state."""
        client = self._ensure_init()
        code = client.RecoveryStand()
        if code == 0:
            self._standing = True
        logger.info("RecoveryStand command sent, code: %d", code)
        return code

    # === Locomotion ===

    def move(self, vx: float, vy: float, vyaw: float) -> None:
        """Send velocity command (fire-and-forget, no return code).

        Args:
            vx: Forward/backward velocity (m/s). Positive = forward.
            vy: Left/right velocity (m/s). Positive = left.
            vyaw: Rotational velocity (rad/s). Positive = counter-clockwise.
        """
        client = self._ensure_init()
        client.Move(vx, vy, vyaw)

    def stop_move(self) -> int:
        """Send an explicit stop-move command."""
        client = self._ensure_init()
        code = client.StopMove()
        logger.info("StopMove sent, code: %d", code)
        return code

    def stop(self) -> None:
        """Stop all movement (zero velocity)."""
        self.move(0.0, 0.0, 0.0)

    def move_forward(self, speed: float = 0.3) -> None:
        """Move forward at given speed (m/s)."""
        self.move(speed, 0.0, 0.0)

    def move_backward(self, speed: float = 0.3) -> None:
        """Move backward at given speed (m/s)."""
        self.move(-speed, 0.0, 0.0)

    def move_left(self, speed: float = 0.2) -> None:
        """Strafe left at given speed (m/s)."""
        self.move(0.0, speed, 0.0)

    def move_right(self, speed: float = 0.2) -> None:
        """Strafe right at given speed (m/s)."""
        self.move(0.0, -speed, 0.0)

    def turn_left(self, yaw_speed: float = 0.5) -> None:
        """Turn left (counter-clockwise)."""
        self.move(0.0, 0.0, yaw_speed)

    def turn_right(self, yaw_speed: float = 0.5) -> None:
        """Turn right (clockwise)."""
        self.move(0.0, 0.0, -yaw_speed)

    def move_for_duration(
        self, vx: float, vy: float, vyaw: float, duration: float
    ) -> None:
        """Move with given velocity for a specific duration, then stop."""
        self.move(vx, vy, vyaw)
        time.sleep(duration)
        self.stop()

    # === Gaits ===

    def set_static_walk(self) -> int:
        """Switch to static (slow, stable) walking gait."""
        client = self._ensure_init()
        return client.StaticWalk()

    def set_trot_run(self) -> int:
        """Switch to trot/run gait."""
        client = self._ensure_init()
        return client.TrotRun()

    def set_classic_walk(self) -> int:
        """Switch to classic walking gait."""
        client = self._ensure_init()
        return client.ClassicWalk()

    def set_free_walk(self) -> int:
        """Switch to free-walk mode."""
        client = self._ensure_init()
        return client.FreeWalk()

    def set_economic_gait(self) -> int:
        """Switch to energy-efficient gait."""
        client = self._ensure_init()
        return client.EconomicGait()

    # === Speed ===

    def set_speed_level(self, level: int) -> int:
        """Set speed level.

        Args:
            level: Speed level (SDK-defined, typically 0-2).
        """
        client = self._ensure_init()
        return client.SpeedLevel(level)

    # === Special Motions ===

    def front_flip(self) -> int:
        client = self._ensure_init()
        return client.FrontFlip()

    def back_flip(self) -> int:
        client = self._ensure_init()
        return client.BackFlip()

    def left_flip(self) -> int:
        client = self._ensure_init()
        return client.LeftFlip()

    def hello(self) -> int:
        """Wave hello gesture."""
        client = self._ensure_init()
        return client.Hello()

    def stretch(self) -> int:
        client = self._ensure_init()
        return client.Stretch()

    def dance(self, dance_id: int = 1) -> int:
        """Perform a dance routine (1 or 2)."""
        client = self._ensure_init()
        if dance_id == 1:
            return client.Dance1()
        return client.Dance2()

    def heart(self) -> int:
        """Perform heart gesture."""
        client = self._ensure_init()
        return client.Heart()

    def front_jump(self) -> int:
        client = self._ensure_init()
        return client.FrontJump()

    def hand_stand(self) -> int:
        client = self._ensure_init()
        return client.HandStand()

    def free_bound(self) -> int:
        client = self._ensure_init()
        return client.FreeBound()

    def free_jump(self) -> int:
        client = self._ensure_init()
        return client.FreeJump()

    def free_avoid(self) -> int:
        client = self._ensure_init()
        return client.FreeAvoid()

    # === Body Attitude ===

    def set_body_height(self, height: float) -> int:
        """Set body height offset (meters from default)."""
        client = self._ensure_init()
        return client.BodyHeight(height)

    def set_euler(self, roll: float, pitch: float, yaw: float) -> int:
        """Set body orientation (Euler angles in radians).

        Controls the body tilt, which effectively moves the head camera
        since the camera is body-mounted.

        Args:
            roll: Roll angle (rad).
            pitch: Pitch angle (rad). Positive = look up.
            yaw: Yaw angle (rad). Positive = look left.
        """
        client = self._ensure_init()
        return client.Euler(roll, pitch, yaw)

    def look_up(self, angle: float = 0.3) -> int:
        return self.set_euler(0.0, angle, 0.0)

    def look_down(self, angle: float = 0.3) -> int:
        return self.set_euler(0.0, -angle, 0.0)

    def look_left(self, angle: float = 0.3) -> int:
        return self.set_euler(0.0, 0.0, angle)

    def look_right(self, angle: float = 0.3) -> int:
        return self.set_euler(0.0, 0.0, -angle)

    def look_center(self) -> int:
        return self.set_euler(0.0, 0.0, 0.0)

    # === Obstacle Avoidance Mode ===

    def switch_avoid_mode(self, on: bool) -> int:
        """Enable or disable built-in obstacle avoidance during movement."""
        client = self._ensure_init()
        return client.SwitchAvoidMode(on)

    # === Recovery ===

    def set_auto_recovery(self, on: bool) -> int:
        """Enable or disable automatic recovery after falling."""
        client = self._ensure_init()
        return client.AutoRecoverySet(on)

    @property
    def is_standing(self) -> bool:
        return self._standing
