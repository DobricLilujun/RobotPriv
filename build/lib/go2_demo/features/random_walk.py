"""Feature 1: Random Walking with Obstacle Avoidance.

The robot performs random forward/backward/turning movements while
the obstacle avoidance system prevents collisions. The VLM is optionally
used to describe the scene as the robot explores.
"""

import logging
import random
import threading
import time
from typing import Optional

from ..robot.motion import GO2Motion
from ..robot.obstacle_avoidance import GO2ObstacleAvoidance

logger = logging.getLogger(__name__)

# Movement parameter ranges
FORWARD_SPEED_RANGE = (0.2, 0.5)   # m/s
BACKWARD_SPEED_RANGE = (0.1, 0.3)  # m/s
TURN_SPEED_RANGE = (0.3, 0.8)      # rad/s
MOVE_DURATION_RANGE = (1.0, 3.0)   # seconds
PAUSE_DURATION_RANGE = (0.5, 1.5)  # seconds


class RandomWalkFeature:
    """Random walking with obstacle avoidance.

    The robot randomly selects movement actions (forward, backward, turn)
    and executes them through the obstacle avoidance system. The OA system
    automatically adjusts the robot's path to avoid collisions.
    """

    def __init__(
        self,
        motion: GO2Motion,
        obstacle_avoidance: GO2ObstacleAvoidance,
    ):
        self._motion = motion
        self._oa = obstacle_avoidance
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._step_count = 0

    def start(self) -> None:
        """Start the random walk behavior."""
        if self._running:
            logger.warning("Random walk already running")
            return

        # Ensure the robot is standing
        if not self._motion.is_standing:
            logger.info("Standing up before random walk...")
            self._motion.stand_up()
            time.sleep(1.0)

        # Enable obstacle avoidance and take API control
        self._oa.enable()
        self._oa.take_api_control()

        self._running = True
        self._step_count = 0
        self._thread = threading.Thread(
            target=self._walk_loop, daemon=True, name="random-walk"
        )
        self._thread.start()
        logger.info("Random walk started")

    def stop(self) -> None:
        """Stop the random walk behavior."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

        # Stop and release control
        self._oa.safe_shutdown()
        logger.info("Random walk stopped after %d steps", self._step_count)

    def _walk_loop(self) -> None:
        """Main random walk loop."""
        actions = [
            self._go_forward,
            self._go_backward,
            self._turn_random,
            self._strafe,
            self._forward_with_turn,
        ]
        # Weight forward motion more heavily for natural exploration
        weights = [0.35, 0.10, 0.20, 0.10, 0.25]

        while self._running:
            action = random.choices(actions, weights=weights, k=1)[0]
            try:
                action()
                self._step_count += 1
            except Exception:
                logger.exception("Error during random walk action")
                self._oa.stop()

            # Pause between actions
            pause = random.uniform(*PAUSE_DURATION_RANGE)
            self._oa.stop()
            time.sleep(pause)

    def _go_forward(self) -> None:
        """Move forward at random speed for a random duration."""
        speed = random.uniform(*FORWARD_SPEED_RANGE)
        duration = random.uniform(*MOVE_DURATION_RANGE)
        logger.info("Forward: %.2f m/s for %.1fs", speed, duration)
        self._oa.move(speed, 0.0, 0.0)
        self._interruptible_sleep(duration)

    def _go_backward(self) -> None:
        """Move backward at random speed for a random duration."""
        speed = random.uniform(*BACKWARD_SPEED_RANGE)
        duration = random.uniform(0.5, 1.5)  # Shorter backward moves
        logger.info("Backward: %.2f m/s for %.1fs", speed, duration)
        self._oa.move(-speed, 0.0, 0.0)
        self._interruptible_sleep(duration)

    def _turn_random(self) -> None:
        """Turn in a random direction for a random duration."""
        direction = random.choice([-1, 1])
        speed = random.uniform(*TURN_SPEED_RANGE) * direction
        duration = random.uniform(0.5, 2.0)
        logger.info("Turn: %.2f rad/s for %.1fs", speed, duration)
        self._oa.move(0.0, 0.0, speed)
        self._interruptible_sleep(duration)

    def _strafe(self) -> None:
        """Strafe left or right randomly."""
        direction = random.choice([-1, 1])
        speed = random.uniform(0.1, 0.2) * direction
        duration = random.uniform(0.5, 1.5)
        logger.info("Strafe: %.2f m/s for %.1fs", speed, duration)
        self._oa.move(0.0, speed, 0.0)
        self._interruptible_sleep(duration)

    def _forward_with_turn(self) -> None:
        """Move forward while turning (curved path)."""
        vx = random.uniform(0.2, 0.4)
        vyaw = random.uniform(-0.5, 0.5)
        duration = random.uniform(1.0, 2.5)
        logger.info("Curved: vx=%.2f vyaw=%.2f for %.1fs", vx, vyaw, duration)
        self._oa.move(vx, 0.0, vyaw)
        self._interruptible_sleep(duration)

    def _interruptible_sleep(self, duration: float) -> None:
        """Sleep that can be interrupted when stop() is called."""
        end = time.time() + duration
        while self._running and time.time() < end:
            time.sleep(0.1)

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def step_count(self) -> int:
        return self._step_count
