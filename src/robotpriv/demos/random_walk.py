from __future__ import annotations

import random
import time

from robotpriv.go2.controller import Go2Controller


def run_random_walk(controller: Go2Controller, duration_s: float = 30.0) -> None:
    controller.set_obstacle_avoidance(True)
    end = time.time() + duration_s

    try:
        while time.time() < end:
            vx = random.choice([-0.35, -0.25, 0.25, 0.35])
            ok = controller.safe_walk(vx=vx, duration_s=random.uniform(0.4, 1.1))
            if not ok:
                continue

            if random.random() < 0.4:
                controller.walk(vx=0.0, vyaw=random.choice([-0.6, 0.6]), duration_s=0.4)
    finally:
        controller.walk(vx=0.0, duration_s=0.1)
        controller.set_obstacle_avoidance(False)
