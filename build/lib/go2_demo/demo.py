"""GO2 Interactive Demo Application.

Brings together all modules: robot control, VLM, voice input, and features
into an interactive demo that can be controlled via voice commands and CLI.
"""

import argparse
import logging
import signal
import sys
import threading
import time
from typing import Optional

import cv2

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


class GO2Demo:
    """Main demo application orchestrator."""

    def __init__(self, config: DemoConfig):
        self._config = config
        self._shutdown_event = threading.Event()

        # Components (initialized in setup())
        self._conn: Optional[GO2Connection] = None
        self._motion: Optional[GO2Motion] = None
        self._video: Optional[GO2Video] = None
        self._oa: Optional[GO2ObstacleAvoidance] = None
        self._vlm: Optional[VLMManager] = None
        self._pipeline: Optional[VLMVideoPipeline] = None
        self._voice: Optional[VoiceListener] = None
        self._random_walk: Optional[RandomWalkFeature] = None
        self._face_tracking: Optional[FaceTrackingFeature] = None

    def setup(self) -> None:
        """Initialize all components."""
        cfg = self._config

        # 1. Robot connection
        logger.info("Connecting to GO2...")
        self._conn = GO2Connection(cfg.robot.network_interface)
        self._conn.connect()

        # 2. Motion control
        logger.info("Initializing motion control...")
        self._motion = GO2Motion(timeout=cfg.robot.sport_timeout)
        self._motion.init()

        # 3. Video streaming
        logger.info("Initializing video stream...")
        self._video = GO2Video(timeout=cfg.robot.video_timeout)
        self._video.init()
        self._video.start_stream(fps_target=cfg.video_stream_fps)

        # 4. Obstacle avoidance
        logger.info("Initializing obstacle avoidance...")
        self._oa = GO2ObstacleAvoidance(timeout=cfg.robot.oa_timeout)
        self._oa.init()

        # 5. VLM
        logger.info("Setting up VLM...")
        self._vlm = VLMManager()
        if cfg.vlm.backend == "pytorch":
            self._vlm.register_pytorch(
                model_name=cfg.vlm.pytorch_model,
                device=cfg.vlm.pytorch_device,
                max_new_tokens=cfg.vlm.pytorch_max_tokens,
            )
            self._vlm.activate(BackendType.PYTORCH)
        elif cfg.vlm.backend == "gguf":
            self._vlm.register_gguf(
                gguf_repo=cfg.vlm.gguf_repo,
                host=cfg.vlm.gguf_host,
                port=cfg.vlm.gguf_port,
                llama_server_bin=cfg.vlm.gguf_server_bin,
                auto_start_server=cfg.vlm.gguf_auto_start,
                server_url=cfg.vlm.gguf_server_url,
            )
            self._vlm.activate(BackendType.GGUF)
        else:
            # Register both, activate whatever is specified
            self._vlm.register_pytorch(
                model_name=cfg.vlm.pytorch_model,
                device=cfg.vlm.pytorch_device,
                max_new_tokens=cfg.vlm.pytorch_max_tokens,
            )
            self._vlm.register_gguf(
                gguf_repo=cfg.vlm.gguf_repo,
                host=cfg.vlm.gguf_host,
                port=cfg.vlm.gguf_port,
                llama_server_bin=cfg.vlm.gguf_server_bin,
                auto_start_server=cfg.vlm.gguf_auto_start,
                server_url=cfg.vlm.gguf_server_url,
            )
            self._vlm.activate(BackendType.PYTORCH)

        # 6. VLM-Video pipeline
        self._pipeline = VLMVideoPipeline(self._video, self._vlm)

        # 7. Features
        if cfg.features.random_walk_enabled:
            self._random_walk = RandomWalkFeature(self._motion, self._oa)

        if cfg.features.face_tracking_enabled:
            self._face_tracking = FaceTrackingFeature(self._motion, self._video)

        # 8. Voice input
        if cfg.voice.enabled:
            self._voice = VoiceListener(
                model_path=cfg.voice.vosk_model_path,
                sample_rate=cfg.voice.sample_rate,
                use_vosk=cfg.voice.use_vosk,
            )
            self._voice.register_callback(self._handle_voice_command)

        logger.info("All components initialized")

    def _handle_voice_command(self, text: str) -> None:
        """Process a recognized voice command."""
        text_lower = text.lower().strip()
        logger.info("Processing voice command: '%s'", text_lower)

        # --- Face tracking triggers ---
        if any(phrase in text_lower for phrase in ["look at me", "follow me", "track me"]):
            if self._face_tracking and not self._face_tracking.is_tracking:
                # Stop random walk if running
                if self._random_walk and self._random_walk.is_running:
                    self._random_walk.stop()
                self._face_tracking.start_tracking()
                logger.info("Face tracking activated by voice")
            return

        if any(phrase in text_lower for phrase in ["stop tracking", "stop looking", "stop following"]):
            if self._face_tracking and self._face_tracking.is_tracking:
                self._face_tracking.stop_tracking()
                logger.info("Face tracking deactivated by voice")
            return

        # --- Random walk triggers ---
        if any(phrase in text_lower for phrase in ["go walk", "start walking", "explore", "random walk"]):
            if self._random_walk and not self._random_walk.is_running:
                if self._face_tracking and self._face_tracking.is_tracking:
                    self._face_tracking.stop_tracking()
                self._random_walk.start()
                logger.info("Random walk activated by voice")
            return

        if any(phrase in text_lower for phrase in ["stop walking", "stop", "halt", "come back"]):
            if self._random_walk and self._random_walk.is_running:
                self._random_walk.stop()
            if self._face_tracking and self._face_tracking.is_tracking:
                self._face_tracking.stop_tracking()
            self._motion.stop()
            logger.info("All movement stopped by voice")
            return

        # --- Basic motion ---
        if "stand up" in text_lower:
            self._motion.stand_up()
            return
        if "sit down" in text_lower or "lie down" in text_lower:
            self._motion.stand_down()
            return
        if "say hello" in text_lower or "wave" in text_lower:
            self._motion.hello()
            return

        # --- VLM interaction ---
        if any(phrase in text_lower for phrase in ["what do you see", "describe", "look around"]):
            desc = self._pipeline.describe_current_view()
            logger.info("VLM description: %s", desc)
            print(f"\n[VLM] {desc}\n")
            return

        # Treat any other text as a VLM question about the scene
        if len(text_lower) > 5:
            answer = self._pipeline.ask_about_view(text)
            logger.info("VLM answer: %s", answer)
            print(f"\n[VLM] {answer}\n")

    def run_interactive(self) -> None:
        """Run the demo in interactive CLI mode with voice support."""
        # Start voice listener
        if self._voice:
            self._voice.start()

        # Install signal handler for clean shutdown
        def _signal_handler(sig, frame):
            print("\nShutting down...")
            self._shutdown_event.set()

        signal.signal(signal.SIGINT, _signal_handler)

        print("\n" + "=" * 60)
        print("  GO2 Interactive Demo")
        print("=" * 60)
        print("\nCommands:")
        print("  look at me     - Start face tracking")
        print("  stop tracking  - Stop face tracking")
        print("  go walk        - Start random walk with obstacle avoidance")
        print("  stop walking   - Stop random walk")
        print("  describe       - VLM describes current camera view")
        print("  stand up       - Robot stands up")
        print("  sit down       - Robot sits down")
        print("  hello          - Wave hello gesture")
        print("  show camera    - Show live camera feed")
        print("  switch vlm     - Switch VLM backend (pytorch/gguf)")
        print("  quit           - Exit the demo")
        print("\n  Or speak any command / question for VLM interaction.")
        print("=" * 60 + "\n")

        while not self._shutdown_event.is_set():
            try:
                cmd = input("go2> ").strip().lower()
            except EOFError:
                break

            if not cmd:
                continue

            if cmd in ("quit", "exit", "q"):
                break

            if cmd == "show camera":
                self._show_camera_window()
                continue

            if cmd == "switch vlm":
                self._switch_vlm_backend()
                continue

            # Process as voice command
            self._handle_voice_command(cmd)

        self.shutdown()

    def _show_camera_window(self) -> None:
        """Show a live camera window with face detection overlay."""
        print("Showing camera feed. Press ESC to close.")
        while True:
            frame = self._video.get_latest_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            # Add face detection overlay if tracking feature available
            if self._face_tracking:
                frame = self._face_tracking.annotate_frame(frame)

            cv2.imshow("GO2 Camera", frame)
            if cv2.waitKey(20) == 27:  # ESC
                break
        cv2.destroyWindow("GO2 Camera")

    def _switch_vlm_backend(self) -> None:
        """Switch between PyTorch and GGUF VLM backends."""
        if self._vlm is None:
            print("VLM not initialized")
            return

        current = self._vlm.active_backend_type
        if current == BackendType.PYTORCH:
            target = BackendType.GGUF
        else:
            target = BackendType.PYTORCH

        try:
            print(f"Switching VLM backend to {target.value}...")
            self._vlm.activate(target)
            print(f"VLM backend now: {target.value}")
        except Exception as e:
            print(f"Failed to switch backend: {e}")

    def shutdown(self) -> None:
        """Gracefully shut down all components."""
        logger.info("Shutting down demo...")

        if self._random_walk and self._random_walk.is_running:
            self._random_walk.stop()

        if self._face_tracking and self._face_tracking.is_tracking:
            self._face_tracking.stop_tracking()

        if self._voice and self._voice.is_listening:
            self._voice.stop()

        if self._video and self._video.is_streaming:
            self._video.stop_stream()

        if self._pipeline:
            self._pipeline.stop_auto_describe()

        if self._vlm:
            self._vlm.shutdown()

        if self._oa:
            self._oa.safe_shutdown()

        logger.info("Demo shutdown complete")


def build_config_from_args(args: argparse.Namespace) -> DemoConfig:
    """Build DemoConfig from parsed CLI arguments."""
    from .config import RobotConfig, VLMConfig, VoiceConfig, FeatureConfig

    return DemoConfig(
        robot=RobotConfig(network_interface=args.interface),
        vlm=VLMConfig(
            backend=args.vlm_backend,
            pytorch_model=args.vlm_model,
            gguf_server_url=args.gguf_url,
            gguf_auto_start=args.gguf_url is None,
        ),
        voice=VoiceConfig(
            enabled=not args.no_voice,
            use_vosk=not args.use_google_stt,
            vosk_model_path=args.vosk_model,
        ),
        features=FeatureConfig(
            random_walk_enabled=True,
            face_tracking_enabled=True,
        ),
        log_level=args.log_level,
    )


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="GO2 Interactive Demo with VLM and Voice Control"
    )
    parser.add_argument(
        "--interface", "-i", type=str, default=None,
        help="Network interface for GO2 connection (e.g., eth0, enp2s0)"
    )
    parser.add_argument(
        "--vlm-backend", choices=["pytorch", "gguf"], default="pytorch",
        help="VLM backend to use (default: pytorch)"
    )
    parser.add_argument(
        "--vlm-model", type=str,
        default="HuggingFaceTB/SmolVLM-500M-Instruct",
        help="HuggingFace model name for PyTorch backend"
    )
    parser.add_argument(
        "--gguf-url", type=str, default=None,
        help="URL of already-running llama-server (e.g., http://localhost:8080)"
    )
    parser.add_argument(
        "--no-voice", action="store_true",
        help="Disable voice input"
    )
    parser.add_argument(
        "--use-google-stt", action="store_true",
        help="Use Google STT instead of Vosk for speech recognition"
    )
    parser.add_argument(
        "--vosk-model", type=str, default=None,
        help="Path to Vosk model directory"
    )
    parser.add_argument(
        "--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO", help="Logging level"
    )

    args = parser.parse_args()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config = build_config_from_args(args)

    demo = GO2Demo(config)
    try:
        demo.setup()
        demo.run_interactive()
    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception:
        logger.exception("Fatal error")
    finally:
        demo.shutdown()


if __name__ == "__main__":
    main()
