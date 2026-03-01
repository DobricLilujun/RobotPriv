"""Voice Input Listener.

Provides microphone-based speech-to-text using the Vosk offline STT engine
(lightweight, runs locally). Falls back to Google speech_recognition if Vosk
is unavailable.
"""

import json
import logging
import queue
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)


class VoiceListener:
    """Microphone-based voice command listener.

    Uses the `vosk` library for offline speech recognition (recommended),
    or `speech_recognition` with Google as a fallback.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        sample_rate: int = 16000,
        use_vosk: bool = True,
    ):
        """Initialize the voice listener.

        Args:
            model_path: Path to a Vosk model directory. If None, downloads
                a small English model automatically.
            sample_rate: Audio sample rate in Hz.
            use_vosk: If True, use Vosk. If False, use speech_recognition.
        """
        self._model_path = model_path
        self._sample_rate = sample_rate
        self._use_vosk = use_vosk
        self._listening = False
        self._thread: Optional[threading.Thread] = None
        self._command_queue: queue.Queue[str] = queue.Queue()
        self._callbacks: list[Callable[[str], None]] = []

    def register_callback(self, callback: Callable[[str], None]) -> None:
        """Register a callback that fires when a voice command is recognized.

        Args:
            callback: Function receiving the recognized text string.
        """
        self._callbacks.append(callback)

    def start(self) -> None:
        """Start listening for voice commands in a background thread."""
        if self._listening:
            logger.warning("Already listening")
            return

        self._listening = True
        if self._use_vosk:
            self._thread = threading.Thread(
                target=self._vosk_listen_loop, daemon=True, name="voice-listener"
            )
        else:
            self._thread = threading.Thread(
                target=self._sr_listen_loop, daemon=True, name="voice-listener"
            )
        self._thread.start()
        logger.info("Voice listener started (backend=%s)",
                     "vosk" if self._use_vosk else "speech_recognition")

    def stop(self) -> None:
        """Stop listening."""
        self._listening = False
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        logger.info("Voice listener stopped")

    def get_command(self, timeout: Optional[float] = None) -> Optional[str]:
        """Get the next recognized command from the queue.

        Args:
            timeout: Max seconds to wait. None = non-blocking.

        Returns:
            Recognized text, or None if no command available.
        """
        try:
            return self._command_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def _dispatch(self, text: str) -> None:
        """Send recognized text to callbacks and the command queue."""
        text = text.strip()
        if not text:
            return
        logger.info("Voice command: %s", text)
        self._command_queue.put(text)
        for cb in self._callbacks:
            try:
                cb(text)
            except Exception:
                logger.exception("Voice callback error")

    # --- Vosk backend ---

    def _vosk_listen_loop(self) -> None:
        """Continuous listening loop using Vosk."""
        try:
            import sounddevice as sd
            from vosk import Model, KaldiRecognizer
        except ImportError as e:
            logger.error(
                "Vosk dependencies not installed. "
                "Install with: pip install vosk sounddevice\n%s", e
            )
            return

        if self._model_path:
            model = Model(self._model_path)
        else:
            # Vosk auto-downloads a small model if no path given
            model = Model(lang="en")

        recognizer = KaldiRecognizer(model, self._sample_rate)

        audio_queue: queue.Queue[bytes] = queue.Queue()

        def _audio_callback(indata, frames, time_info, status):
            if status:
                logger.warning("Audio status: %s", status)
            audio_queue.put(bytes(indata))

        with sd.RawInputStream(
            samplerate=self._sample_rate,
            blocksize=4000,
            dtype="int16",
            channels=1,
            callback=_audio_callback,
        ):
            logger.info("Vosk listening...")
            while self._listening:
                try:
                    data = audio_queue.get(timeout=0.5)
                except queue.Empty:
                    continue

                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get("text", "")
                    self._dispatch(text)

    # --- speech_recognition fallback ---

    def _sr_listen_loop(self) -> None:
        """Continuous listening loop using speech_recognition."""
        try:
            import speech_recognition as sr
        except ImportError:
            logger.error(
                "speech_recognition not installed. "
                "Install with: pip install SpeechRecognition pyaudio"
            )
            return

        recognizer = sr.Recognizer()
        mic = sr.Microphone(sample_rate=self._sample_rate)

        with mic as source:
            recognizer.adjust_for_ambient_noise(source, duration=1)
            logger.info("speech_recognition listening...")

        while self._listening:
            try:
                with mic as source:
                    audio = recognizer.listen(source, timeout=2, phrase_time_limit=10)
                text = recognizer.recognize_google(audio)
                self._dispatch(text)
            except Exception:
                # Timeout, unrecognized, or network error - just continue
                continue

    @property
    def is_listening(self) -> bool:
        return self._listening
