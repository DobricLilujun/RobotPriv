"""GGUF-based SmolVLM backend using llama-server's OpenAI-compatible API."""

import base64
import io
import json
import logging
import subprocess
import time
from typing import Optional

import cv2
import numpy as np
import requests

from .base import VLMBackend

logger = logging.getLogger(__name__)

DEFAULT_GGUF_REPO = "ggml-org/SmolVLM-500M-Instruct-GGUF"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8899


class SmolVLMGGUF(VLMBackend):
    """SmolVLM backend using llama-server with GGUF model.

    Starts a llama-server process and communicates via the
    OpenAI-compatible /v1/chat/completions endpoint.
    """

    def __init__(
        self,
        gguf_repo: str = DEFAULT_GGUF_REPO,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        llama_server_bin: str = "llama-server",
        auto_start_server: bool = True,
        server_url: Optional[str] = None,
    ):
        """Initialize GGUF backend.

        Args:
            gguf_repo: HuggingFace repo for GGUF model (used with -hf flag).
            host: Host for llama-server.
            port: Port for llama-server.
            llama_server_bin: Path to llama-server binary.
            auto_start_server: If True, automatically start llama-server.
            server_url: If provided, use this URL directly instead of
                starting a server (e.g., "http://localhost:8080").
        """
        self._gguf_repo = gguf_repo
        self._host = host
        self._port = port
        self._bin = llama_server_bin
        self._auto_start = auto_start_server
        self._server_process: Optional[subprocess.Popen] = None
        self._loaded = False

        if server_url:
            self._base_url = server_url.rstrip("/")
        else:
            self._base_url = f"http://{host}:{port}"

    def load(self) -> None:
        """Start the llama-server (if auto_start) and wait for it to be ready."""
        if self._auto_start:
            self._start_server()

        # Wait for the server to be ready
        self._wait_for_server(timeout=120)
        self._loaded = True
        logger.info("GGUF SmolVLM server ready at %s", self._base_url)

    def _start_server(self) -> None:
        """Start the llama-server process."""
        cmd = [
            self._bin,
            "-hf", self._gguf_repo,
            "--host", self._host,
            "--port", str(self._port),
        ]
        logger.info("Starting llama-server: %s", " ".join(cmd))
        self._server_process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        logger.info("llama-server started with PID %d", self._server_process.pid)

    def _wait_for_server(self, timeout: float = 120) -> None:
        """Poll the server health endpoint until ready."""
        url = f"{self._base_url}/health"
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                resp = requests.get(url, timeout=2)
                if resp.status_code == 200:
                    return
            except requests.ConnectionError:
                pass
            time.sleep(1.0)
        raise TimeoutError(
            f"llama-server did not become ready within {timeout}s"
        )

    def _frame_to_base64(self, image: np.ndarray) -> str:
        """Encode a BGR frame as a base64 JPEG string."""
        _, buffer = cv2.imencode(".jpg", image)
        return base64.b64encode(buffer).decode("utf-8")

    def _chat_completion(self, image: np.ndarray, text_prompt: str) -> str:
        """Send a multimodal chat completion request."""
        if not self._loaded:
            raise RuntimeError("Server not loaded. Call load() first.")

        b64_img = self._frame_to_base64(image)

        payload = {
            "model": "smolvlm",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64_img}"
                            },
                        },
                        {"type": "text", "text": text_prompt},
                    ],
                }
            ],
            "max_tokens": 256,
            "temperature": 0.7,
        }

        url = f"{self._base_url}/v1/chat/completions"
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()

        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def describe_image(
        self, image: np.ndarray, prompt: str = "Describe what you see."
    ) -> str:
        return self._chat_completion(image, prompt)

    def query_image(self, image: np.ndarray, question: str) -> str:
        return self._chat_completion(image, question)

    def is_loaded(self) -> bool:
        return self._loaded

    def unload(self) -> None:
        """Stop the llama-server process."""
        if self._server_process is not None:
            self._server_process.terminate()
            try:
                self._server_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._server_process.kill()
            self._server_process = None
            logger.info("llama-server stopped")
        self._loaded = False
