from __future__ import annotations

import argparse

from robotpriv.audio import StdinVoiceFallback, WhisperVoiceIO
from robotpriv.demos import run_look_at_me_demo, run_random_walk
from robotpriv.go2 import Go2Controller, MockConfig, MockGo2Adapter, UnitreeConnectionConfig, UnitreeGo2EduAdapter
from robotpriv.interaction import Go2InteractionAgent
from robotpriv.vlm import build_vlm


def _build_controller(args) -> Go2Controller:
    if args.mock:
        adapter = MockGo2Adapter(MockConfig(video_source=args.video_source))
    else:
        adapter = UnitreeGo2EduAdapter(
            UnitreeConnectionConfig(network_interface=args.iface, camera_device=args.video_source)
        )
    return Go2Controller(adapter)


def _build_voice(args):
    if args.voice == "stdin":
        return StdinVoiceFallback()
    return WhisperVoiceIO()


def main() -> None:
    parser = argparse.ArgumentParser(description="RobotPriv GO2 EDU demos")
    parser.add_argument("--mock", action="store_true", help="Use local mock adapter instead of real GO2")
    parser.add_argument("--iface", default="eth0", help="GO2 network interface for SDK2")
    parser.add_argument("--video-source", default=None, help="OpenCV video source (index or path)")

    sub = parser.add_subparsers(dest="cmd", required=True)

    p_walk = sub.add_parser("random-walk", help="Random forward/backward walking with obstacle avoidance")
    p_walk.add_argument("--duration", type=float, default=30.0)

    p_look = sub.add_parser("look-at-me", help='Voice command "look at me" + face tracking + SmolVLM scene Q&A')
    p_look.add_argument("--vlm-backend", choices=["torch", "gguf"], default="torch")
    p_look.add_argument("--torch-model-id", default="HuggingFaceTB/SmolVLM-Instruct")
    p_look.add_argument("--torch-device", default="cpu")
    p_look.add_argument("--gguf-base-url", default="http://127.0.0.1:8080/v1")
    p_look.add_argument("--gguf-model", default="smolvlm")
    p_look.add_argument("--voice", choices=["whisper", "stdin"], default="stdin")

    args = parser.parse_args()

    if isinstance(args.video_source, str) and args.video_source and args.video_source.isdigit():
        args.video_source = int(args.video_source)

    controller = _build_controller(args)
    controller.connect()

    try:
        if args.cmd == "random-walk":
            controller.stand_up()
            run_random_walk(controller=controller, duration_s=args.duration)
            return

        voice = _build_voice(args)
        vlm = build_vlm(
            args.vlm_backend,
            torch_model_id=args.torch_model_id,
            torch_device=args.torch_device,
            gguf_base_url=args.gguf_base_url,
            gguf_model=args.gguf_model,
        )
        controller.stand_up()
        agent = Go2InteractionAgent(controller=controller, vlm=vlm, voice=voice)
        run_look_at_me_demo(agent)
    finally:
        controller.close()


if __name__ == "__main__":
    main()
