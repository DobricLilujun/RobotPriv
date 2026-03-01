from __future__ import annotations

import time

from robotpriv.go2.controller import Go2Controller
from robotpriv.interaction.face_tracking import FaceTracker
from robotpriv.vlm.base import VisionLanguageModel


class Go2InteractionAgent:
    def __init__(
        self,
        controller: Go2Controller,
        vlm: VisionLanguageModel,
        voice,
    ) -> None:
        self.controller = controller
        self.vlm = vlm
        self.voice = voice
        self.face_tracker = FaceTracker(controller)

    def answer_scene_question(self, user_prompt: str) -> str:
        frame = self.controller.grab_frame()
        if frame is None:
            return "I cannot read the camera feed right now."
        return self.vlm.answer_about_frame(frame, user_prompt)

    def run_look_at_me_loop(self, timeout_s: float = 20.0) -> bool:
        end = time.time() + timeout_s
        tracked_once = False
        while time.time() < end:
            frame = self.controller.grab_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            tracked = self.face_tracker.update(frame)
            tracked_once = tracked_once or tracked
            time.sleep(0.03)
        return tracked_once

    def command_loop(self) -> None:
        self.controller.set_obstacle_avoidance(True)
        self.voice.speak("Ready. Say a command.")
        while True:
            text = self.voice.listen().lower().strip()
            if not text:
                continue
            done, reply = self.handle_text_command(text)
            if reply:
                self.voice.speak(reply)
            if done:
                break

    def handle_text_command(self, text: str) -> tuple[bool, str]:
        text = text.lower().strip()
        if "quit" in text or "exit" in text:
            return True, "Stopping."
        if "stand up" in text:
            self.controller.stand_up()
            return False, "Standing up."
        if "stand down" in text or "lie down" in text:
            self.controller.stand_down()
            return False, "Standing down."
        if "recovery" in text:
            self.controller.recovery_stand()
            return False, "Recovery stand."
        if "say hello" in text or text == "hello":
            self.controller.hello()
            return False, "Hello."
        if "forward" in text:
            self.controller.safe_walk(vx=0.28, duration_s=0.9)
            return False, "Moving forward."
        if "backward" in text or "back" in text:
            self.controller.walk(vx=-0.26, duration_s=0.8)
            return False, "Moving backward."
        if "left" in text:
            self.controller.walk(vx=0.0, vyaw=0.6, duration_s=0.5)
            return False, "Turning left."
        if "right" in text:
            self.controller.walk(vx=0.0, vyaw=-0.6, duration_s=0.5)
            return False, "Turning right."
        if "stop" in text:
            self.controller.walk(vx=0.0, duration_s=0.1)
            return False, "Stopped."
        if "look at me" in text:
            ok = self.run_look_at_me_loop(timeout_s=15.0)
            return False, "Face lock finished." if ok else "I could not detect a face."
        if "what do you see" in text or "describe" in text:
            answer = self.answer_scene_question("Describe the scene briefly and mention people or obstacles.")
            return False, answer
        return False, "Command not recognized."
