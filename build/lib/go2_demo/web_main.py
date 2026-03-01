"""CLI launcher for the GO2 web GUI server."""

import argparse
import logging

import uvicorn

from .config import DemoConfig, RobotConfig, VLMConfig, VoiceConfig, FeatureConfig
from .web_server import create_app


def main():
    parser = argparse.ArgumentParser(
        description="GO2 Demo Web GUI Server"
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
        help="Use Google STT instead of Vosk"
    )
    parser.add_argument(
        "--vosk-model", type=str, default=None,
        help="Path to Vosk model directory"
    )
    parser.add_argument(
        "--host", type=str, default="0.0.0.0",
        help="Web server bind host (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--port", type=int, default=8080,
        help="Web server port (default: 8080)"
    )
    parser.add_argument(
        "--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO", help="Logging level"
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    config = DemoConfig(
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

    app = create_app(config)

    print(f"\n  GO2 Demo Web GUI starting at http://{args.host}:{args.port}")
    print(f"  Open in your browser to control the robot.\n")

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level.lower())


if __name__ == "__main__":
    main()
