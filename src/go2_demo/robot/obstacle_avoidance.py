"""GO2 Obstacle Avoidance Control.

Wraps the ObstaclesAvoidClient to provide obstacle-aware movement commands.
"""

import logging
import time
from typing import Optional

from unitree_sdk2py.go2.obstacles_avoid.obstacles_avoid_client import (
    ObstaclesAvoidClient,
)

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 3.0


class GO2ObstacleAvoidance:
    """Obstacle avoidance control for the GO2 robot."""

    def __init__(self, timeout: float = DEFAULT_TIMEOUT):
        self._client: Optional[ObstaclesAvoidClient] = None
        self._timeout = timeout
        self._api_control = False

    def init(self) -> None:
        """Initialize the obstacle avoidance client."""
        self._client = ObstaclesAvoidClient()
        self._client.SetTimeout(self._timeout)
        self._client.Init()
        logger.info("ObstaclesAvoidClient initialized")

    def _ensure_init(self) -> ObstaclesAvoidClient:
        if self._client is None:
            raise RuntimeError(
                "ObstacleAvoidance not initialized. Call init() first."
            )
        return self._client

    def enable(self) -> None:
        """Enable obstacle avoidance. Blocks until confirmed on."""
        client = self._ensure_init()
        while True:
            code, enabled = client.SwitchGet()
            if code == 0 and enabled:
                break
            client.SwitchSet(True)
            time.sleep(0.1)
        logger.info("Obstacle avoidance enabled")

    def disable(self) -> None:
        """Disable obstacle avoidance."""
        client = self._ensure_init()
        client.SwitchSet(False)
        logger.info("Obstacle avoidance disabled")

    def is_enabled(self) -> bool:
        """Check if obstacle avoidance is currently enabled."""
        client = self._ensure_init()
        code, enabled = client.SwitchGet()
        if code != 0:
            logger.error("Failed to get switch state, code: %d", code)
            return False
        return enabled

    def take_api_control(self) -> None:
        """Take movement control from the remote controller to the API."""
        client = self._ensure_init()
        client.UseRemoteCommandFromApi(True)
        self._api_control = True
        logger.info("API control enabled for obstacle avoidance movement")

    def release_api_control(self) -> None:
        """Release movement control back to the remote controller."""
        client = self._ensure_init()
        client.UseRemoteCommandFromApi(False)
        self._api_control = False
        logger.info("API control released")

    def move(self, vx: float, vy: float, vyaw: float) -> None:
        """Send a movement command with obstacle avoidance active.

        The obstacle avoidance system will automatically modify the
        trajectory to avoid obstacles detected by the robot's sensors.

        Args:
            vx: Forward/backward velocity (m/s). Positive = forward.
            vy: Left/right velocity (m/s). Positive = left.
            vyaw: Rotational velocity (rad/s).
        """
        client = self._ensure_init()
        client.Move(vx, vy, vyaw)

    def stop(self) -> None:
        """Stop movement."""
        self.move(0.0, 0.0, 0.0)

    def move_for_duration(
        self, vx: float, vy: float, vyaw: float, duration: float
    ) -> None:
        """Move with obstacle avoidance for a set duration, then stop."""
        self.move(vx, vy, vyaw)
        time.sleep(duration)
        self.stop()

    def safe_shutdown(self) -> None:
        """Stop movement and release API control."""
        self.stop()
        if self._api_control:
            self.release_api_control()
        logger.info("Obstacle avoidance safe shutdown complete")
