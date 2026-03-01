from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class VoiceConfig:
    sample_rate: int = 16000
    listen_seconds: float = 3.0
    language: str = "en"


class WhisperVoiceIO:
    def __init__(self, config: VoiceConfig | None = None) -> None:
        self.config = config or VoiceConfig()
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "Voice backend requires faster-whisper. "
                "Install with: pip install -e '.[voice]'"
            ) from exc

        self.model = WhisperModel("small", device="cpu", compute_type="int8")

    def listen(self) -> str:
        import scipy.io.wavfile as wavfile
        import sounddevice as sd

        audio = sd.rec(
            int(self.config.listen_seconds * self.config.sample_rate),
            samplerate=self.config.sample_rate,
            channels=1,
            dtype="float32",
        )
        sd.wait()

        audio = np.squeeze(audio, axis=1)
        pcm = np.int16(np.clip(audio, -1.0, 1.0) * 32767)

        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "voice.wav"
            wavfile.write(wav_path.as_posix(), self.config.sample_rate, pcm)
            segments, _ = self.model.transcribe(wav_path.as_posix(), language=self.config.language)
            text = " ".join(seg.text.strip() for seg in segments).strip()
            return text

    def speak(self, text: str) -> None:
        import pyttsx3

        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()


class StdinVoiceFallback:
    """Text fallback for environments without a microphone."""

    def listen(self) -> str:
        return input("command> ").strip()

    def speak(self, text: str) -> None:
        print(f"GO2: {text}")
