"""Configuration for the GO2 Demo."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RobotConfig:
    """GO2 robot connection and control configuration."""
    network_interface: Optional[str] = None
    sport_timeout: float = 5.0
    video_timeout: float = 3.0
    oa_timeout: float = 3.0


@dataclass
class VLMConfig:
    """VLM backend configuration."""
    # "pytorch" or "gguf"
    backend: str = "pytorch"

    # PyTorch backend settings
    pytorch_model: str = "HuggingFaceTB/SmolVLM-500M-Instruct"
    pytorch_device: Optional[str] = None
    pytorch_max_tokens: int = 256

    # GGUF backend settings
    gguf_repo: str = "ggml-org/SmolVLM-500M-Instruct-GGUF"
    gguf_host: str = "127.0.0.1"
    gguf_port: int = 8899
    gguf_server_bin: str = "llama-server"
    gguf_auto_start: bool = True
    gguf_server_url: Optional[str] = None


@dataclass
class VoiceConfig:
    """Voice input configuration."""
    enabled: bool = True
    use_vosk: bool = True
    vosk_model_path: Optional[str] = None
    sample_rate: int = 16000


@dataclass
class FeatureConfig:
    """Feature-specific configuration."""
    # Random walk
    random_walk_enabled: bool = True

    # Face tracking
    face_tracking_enabled: bool = True
    tracking_fps: float = 10.0
    yaw_gain: float = 0.002
    pitch_gain: float = 0.002
    max_yaw: float = 0.5
    max_pitch: float = 0.4


@dataclass
class DemoConfig:
    """Top-level demo configuration."""
    robot: RobotConfig = field(default_factory=RobotConfig)
    vlm: VLMConfig = field(default_factory=VLMConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    video_stream_fps: float = 15.0
    log_level: str = "INFO"
