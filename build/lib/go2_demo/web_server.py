"""Web GUI server for the GO2 Demo.

Provides a FastAPI-based web interface with:
  - MJPEG video streaming from the GO2 front camera
  - WebSocket for real-time status updates and command dispatch
  - REST endpoints for robot control, VLM queries, feature toggling
"""

import asyncio
import base64
import io
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .config import DemoConfig
from .robot.connection import GO2Connection
from .robot.motion import GO2Motion
from .robot.video import GO2Video
from .robot.obstacle_avoidance import GO2ObstacleAvoidance
from .vlm.vlm_manager import VLMManager, BackendType
from .vlm_video_pipeline import VLMVideoPipeline
from .voice.listener import VoiceListener
from .features.random_walk import RandomWalkFeature
from .features.face_tracking import FaceTrackingFeature

logger = logging.getLogger(__name__)

# --- Global state (set by lifespan) ---
_demo_state: Optional["DemoState"] = None


class DemoState:
    """Holds all initialized demo components."""

    def __init__(self, config: DemoConfig):
        self.config = config
        self.conn: Optional[GO2Connection] = None
        self.motion: Optional[GO2Motion] = None
        self.video: Optional[GO2Video] = None
        self.oa: Optional[GO2ObstacleAvoidance] = None
        self.vlm: Optional[VLMManager] = None
        self.pipeline: Optional[VLMVideoPipeline] = None
        self.voice: Optional[VoiceListener] = None
        self.random_walk: Optional[RandomWalkFeature] = None
        self.face_tracking: Optional[FaceTrackingFeature] = None
        self.ws_clients: list[WebSocket] = []
        self.log_messages: list[str] = []

    def setup(self) -> None:
        cfg = self.config

        # 1. Robot connection
        logger.info("Connecting to GO2...")
        self.conn = GO2Connection(cfg.robot.network_interface)
        self.conn.connect()

        # 2. Motion control
        logger.info("Initializing motion control...")
        self.motion = GO2Motion(timeout=cfg.robot.sport_timeout)
        self.motion.init()

        # 3. Video streaming
        logger.info("Initializing video stream...")
        self.video = GO2Video(timeout=cfg.robot.video_timeout)
        self.video.init()
        self.video.start_stream(fps_target=cfg.video_stream_fps)

        # 4. Obstacle avoidance
        logger.info("Initializing obstacle avoidance...")
        self.oa = GO2ObstacleAvoidance(timeout=cfg.robot.oa_timeout)
        self.oa.init()

        # 5. VLM
        logger.info("Setting up VLM...")
        self.vlm = VLMManager()
        if cfg.vlm.backend in ("pytorch", "both"):
            self.vlm.register_pytorch(
                model_name=cfg.vlm.pytorch_model,
                device=cfg.vlm.pytorch_device,
                max_new_tokens=cfg.vlm.pytorch_max_tokens,
            )
        if cfg.vlm.backend in ("gguf", "both"):
            self.vlm.register_gguf(
                gguf_repo=cfg.vlm.gguf_repo,
                host=cfg.vlm.gguf_host,
                port=cfg.vlm.gguf_port,
                llama_server_bin=cfg.vlm.gguf_server_bin,
                auto_start_server=cfg.vlm.gguf_auto_start,
                server_url=cfg.vlm.gguf_server_url,
            )
        # Activate
        if cfg.vlm.backend == "gguf":
            self.vlm.activate(BackendType.GGUF)
        else:
            self.vlm.activate(BackendType.PYTORCH)

        # 6. VLM-Video pipeline
        self.pipeline = VLMVideoPipeline(self.video, self.vlm)

        # 7. Features
        if cfg.features.random_walk_enabled:
            self.random_walk = RandomWalkFeature(self.motion, self.oa)
        if cfg.features.face_tracking_enabled:
            self.face_tracking = FaceTrackingFeature(self.motion, self.video)

        # 8. Voice
        if cfg.voice.enabled:
            self.voice = VoiceListener(
                model_path=cfg.voice.vosk_model_path,
                sample_rate=cfg.voice.sample_rate,
                use_vosk=cfg.voice.use_vosk,
            )

        logger.info("All components initialized for web GUI")

    def shutdown(self) -> None:
        if self.random_walk and self.random_walk.is_running:
            self.random_walk.stop()
        if self.face_tracking and self.face_tracking.is_tracking:
            self.face_tracking.stop_tracking()
        if self.voice and self.voice.is_listening:
            self.voice.stop()
        if self.video and self.video.is_streaming:
            self.video.stop_stream()
        if self.pipeline:
            self.pipeline.stop_auto_describe()
        if self.vlm:
            self.vlm.shutdown()
        if self.oa:
            self.oa.safe_shutdown()

    def get_status(self) -> dict:
        return {
            "connected": self.conn.is_connected if self.conn else False,
            "standing": self.motion.is_standing if self.motion else False,
            "video_streaming": self.video.is_streaming if self.video else False,
            "vlm_backend": self.vlm.active_backend_type.value if self.vlm and self.vlm.active_backend_type else None,
            "vlm_ready": self.vlm.is_ready if self.vlm else False,
            "voice_listening": self.voice.is_listening if self.voice else False,
            "random_walk_active": self.random_walk.is_running if self.random_walk else False,
            "random_walk_steps": self.random_walk.step_count if self.random_walk else 0,
            "face_tracking_active": self.face_tracking.is_tracking if self.face_tracking else False,
            "oa_enabled": self.oa.is_enabled() if self.oa else False,
        }

    async def broadcast_status(self) -> None:
        status = self.get_status()
        msg = json.dumps({"type": "status", "data": status})
        dead = []
        for ws in self.ws_clients:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.remove(ws)

    async def broadcast_log(self, message: str) -> None:
        self.log_messages.append(message)
        if len(self.log_messages) > 200:
            self.log_messages = self.log_messages[-100:]
        msg = json.dumps({"type": "log", "data": message})
        dead = []
        for ws in self.ws_clients:
            try:
                await ws.send_text(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.remove(ws)


# --- Pydantic models ---

class MoveRequest(BaseModel):
    vx: float = 0.0
    vy: float = 0.0
    vyaw: float = 0.0

class VLMQueryRequest(BaseModel):
    prompt: str

class SpeedRequest(BaseModel):
    level: int = 0

class EulerRequest(BaseModel):
    roll: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0


# --- App factory ---

def create_app(config: DemoConfig) -> FastAPI:
    global _demo_state

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        global _demo_state
        state = DemoState(config)
        state.setup()
        _demo_state = state

        # Status broadcast loop
        async def _status_loop():
            while True:
                if _demo_state and _demo_state.ws_clients:
                    await _demo_state.broadcast_status()
                await asyncio.sleep(1.0)

        task = asyncio.create_task(_status_loop())
        yield
        task.cancel()
        state.shutdown()
        _demo_state = None

    app = FastAPI(title="GO2 Demo", lifespan=lifespan)

    # --- HTML page ---
    @app.get("/", response_class=HTMLResponse)
    async def index():
        html_path = Path(__file__).parent / "web" / "index.html"
        return html_path.read_text()

    # --- Video stream ---
    @app.get("/video_feed")
    async def video_feed():
        def generate():
            while True:
                if _demo_state is None or _demo_state.video is None:
                    time.sleep(0.1)
                    continue
                frame = _demo_state.video.get_latest_frame()
                if frame is None:
                    time.sleep(0.05)
                    continue

                # Overlay face boxes if tracking
                if _demo_state.face_tracking:
                    frame = _demo_state.face_tracking.annotate_frame(frame.copy())

                _, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )
                time.sleep(0.066)  # ~15fps

        return StreamingResponse(
            generate(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    # --- WebSocket ---
    @app.websocket("/ws")
    async def websocket_endpoint(ws: WebSocket):
        await ws.accept()
        _demo_state.ws_clients.append(ws)
        # Send initial status
        await ws.send_text(json.dumps({
            "type": "status",
            "data": _demo_state.get_status(),
        }))
        try:
            while True:
                data = await ws.receive_text()
                msg = json.loads(data)
                await _handle_ws_command(msg, ws)
        except WebSocketDisconnect:
            pass
        finally:
            if ws in _demo_state.ws_clients:
                _demo_state.ws_clients.remove(ws)

    async def _handle_ws_command(msg: dict, ws: WebSocket):
        cmd = msg.get("cmd", "")
        s = _demo_state
        response = {"type": "response", "cmd": cmd, "ok": True, "data": ""}

        try:
            # --- Motion commands ---
            if cmd == "stand_up":
                s.motion.stand_up()
                response["data"] = "Standing up"
            elif cmd == "stand_down":
                s.motion.stand_down()
                response["data"] = "Lying down"
            elif cmd == "balance_stand":
                s.motion.balance_stand()
                response["data"] = "Balance stand"
            elif cmd == "sit":
                s.motion.sit()
                response["data"] = "Sitting"
            elif cmd == "recovery_stand":
                s.motion.recovery_stand()
                response["data"] = "Recovery stand"
            elif cmd == "stop":
                s.motion.stop()
                response["data"] = "Stopped"
            elif cmd == "stop_move":
                s.motion.stop_move()
                response["data"] = "Stop move sent"

            # --- Velocity move ---
            elif cmd == "move":
                vx = msg.get("vx", 0.0)
                vy = msg.get("vy", 0.0)
                vyaw = msg.get("vyaw", 0.0)
                s.motion.move(vx, vy, vyaw)
                response["data"] = f"Move vx={vx} vy={vy} vyaw={vyaw}"

            # --- Look / Euler ---
            elif cmd == "look_up":
                s.motion.look_up()
                response["data"] = "Looking up"
            elif cmd == "look_down":
                s.motion.look_down()
                response["data"] = "Looking down"
            elif cmd == "look_left":
                s.motion.look_left()
                response["data"] = "Looking left"
            elif cmd == "look_right":
                s.motion.look_right()
                response["data"] = "Looking right"
            elif cmd == "look_center":
                s.motion.look_center()
                response["data"] = "Looking center"
            elif cmd == "set_euler":
                s.motion.set_euler(
                    msg.get("roll", 0.0),
                    msg.get("pitch", 0.0),
                    msg.get("yaw", 0.0),
                )
                response["data"] = "Euler set"

            # --- Special motions ---
            elif cmd == "hello":
                s.motion.hello()
                response["data"] = "Hello!"
            elif cmd == "stretch":
                s.motion.stretch()
                response["data"] = "Stretching"
            elif cmd == "dance1":
                s.motion.dance(1)
                response["data"] = "Dance 1"
            elif cmd == "dance2":
                s.motion.dance(2)
                response["data"] = "Dance 2"
            elif cmd == "heart":
                s.motion.heart()
                response["data"] = "Heart"
            elif cmd == "front_jump":
                s.motion.front_jump()
                response["data"] = "Front jump"
            elif cmd == "front_flip":
                s.motion.front_flip()
                response["data"] = "Front flip"

            # --- Random walk ---
            elif cmd == "random_walk_start":
                if s.face_tracking and s.face_tracking.is_tracking:
                    s.face_tracking.stop_tracking()
                if s.random_walk:
                    s.random_walk.start()
                    response["data"] = "Random walk started"
            elif cmd == "random_walk_stop":
                if s.random_walk:
                    s.random_walk.stop()
                    response["data"] = "Random walk stopped"

            # --- Face tracking ---
            elif cmd == "face_tracking_start":
                if s.random_walk and s.random_walk.is_running:
                    s.random_walk.stop()
                if s.face_tracking:
                    s.face_tracking.start_tracking()
                    response["data"] = "Face tracking started"
            elif cmd == "face_tracking_stop":
                if s.face_tracking:
                    s.face_tracking.stop_tracking()
                    response["data"] = "Face tracking stopped"

            # --- VLM ---
            elif cmd == "vlm_describe":
                prompt = msg.get("prompt", "Describe what you see briefly.")
                desc = s.pipeline.describe_current_view(prompt)
                response["data"] = desc
            elif cmd == "vlm_query":
                question = msg.get("question", "")
                answer = s.pipeline.ask_about_view(question)
                response["data"] = answer
            elif cmd == "vlm_switch":
                target = msg.get("backend", "pytorch")
                bt = BackendType.PYTORCH if target == "pytorch" else BackendType.GGUF
                s.vlm.activate(bt)
                response["data"] = f"Switched to {target}"

            # --- Voice ---
            elif cmd == "voice_start":
                if s.voice and not s.voice.is_listening:
                    s.voice.register_callback(
                        lambda text: asyncio.run_coroutine_threadsafe(
                            _broadcast_voice_text(text), asyncio.get_event_loop()
                        )
                    )
                    s.voice.start()
                    response["data"] = "Voice started"
            elif cmd == "voice_stop":
                if s.voice and s.voice.is_listening:
                    s.voice.stop()
                    response["data"] = "Voice stopped"

            # --- Obstacle avoidance ---
            elif cmd == "oa_enable":
                s.oa.enable()
                response["data"] = "OA enabled"
            elif cmd == "oa_disable":
                s.oa.disable()
                response["data"] = "OA disabled"

            else:
                response["ok"] = False
                response["data"] = f"Unknown command: {cmd}"

        except Exception as e:
            response["ok"] = False
            response["data"] = str(e)
            logger.exception("WS command error: %s", cmd)

        await ws.send_text(json.dumps(response))
        # Broadcast updated status after command
        await _demo_state.broadcast_status()

    async def _broadcast_voice_text(text: str):
        if _demo_state:
            msg = json.dumps({"type": "voice", "data": text})
            dead = []
            for ws in _demo_state.ws_clients:
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                _demo_state.ws_clients.remove(ws)

    return app
