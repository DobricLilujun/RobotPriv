from __future__ import annotations

import importlib
import os
import platform
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any

import cv2
from flask import Flask, Response, jsonify, request

from robotpriv.demos.random_walk import run_random_walk
from robotpriv.go2 import Go2Controller, MockConfig, MockGo2Adapter, UnitreeConnectionConfig, UnitreeGo2EduAdapter
from robotpriv.interaction import Go2InteractionAgent
from robotpriv.vlm import build_vlm


def _parse_video_source(value: str | None) -> str | int | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value:
        return None
    if value.isdigit():
        return int(value)
    return value


def _run_cmd(args: list[str]) -> tuple[bool, str]:
    try:
        output = subprocess.check_output(args, stderr=subprocess.STDOUT, text=True, timeout=4)
        return True, output.strip()
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)


def preflight_check(network_interface: str, robot_ip: str = "192.168.123.161") -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    checks.append(
        {
            "name": "OS compatibility",
            "ok": platform.system().lower() == "linux",
            "detail": f"Detected OS: {platform.system()} (official quick-start recommends Ubuntu 20.04/22.04).",
        }
    )

    py_ok = tuple(map(int, platform.python_version_tuple()[:2])) >= (3, 8)
    checks.append(
        {
            "name": "Python version",
            "ok": py_ok,
            "detail": f"Detected Python: {platform.python_version()} (unitree_sdk2_python requires >=3.8).",
        }
    )

    try:
        importlib.import_module("unitree_sdk2py")
        checks.append({"name": "SDK import", "ok": True, "detail": "Imported unitree_sdk2py successfully."})
    except Exception as exc:  # noqa: BLE001
        checks.append(
            {
                "name": "SDK import",
                "ok": False,
                "detail": f"Cannot import unitree_sdk2py: {exc}",
            }
        )

    iface_path = f"/sys/class/net/{network_interface}"
    checks.append(
        {
            "name": "Network interface exists",
            "ok": os.path.exists(iface_path),
            "detail": f"Interface: {network_interface}",
        }
    )

    ok_ip, ip_out = _run_cmd(["ip", "-4", "addr", "show", network_interface])
    checks.append(
        {
            "name": "Interface IPv4",
            "ok": ok_ip and "inet 192.168.123." in ip_out,
            "detail": ip_out if ip_out else "No IPv4 output",
        }
    )

    ok_ping, ping_out = _run_cmd(["ping", "-c", "1", "-W", "1", robot_ip])
    checks.append(
        {
            "name": "Ping robot",
            "ok": ok_ping,
            "detail": ping_out,
        }
    )

    return {
        "ok": all(item["ok"] for item in checks),
        "checks": checks,
        "tips": [
            "Set PC Ethernet adapter to 192.168.123.x/24 (avoid 192.168.123.161).",
            "Use the interface name bound to 192.168.123.x as --iface.",
            "If sport service conflicts occur, disable main motion control service as in Unitree quick-start notes.",
        ],
    }


@dataclass
class SessionState:
    controller: Go2Controller | None = None
    agent: Go2InteractionAgent | None = None
    connected: bool = False
    mode: str = "disconnected"


class RobotSession:
    def __init__(self) -> None:
        self.state = SessionState()
        self.lock = threading.Lock()

    def connect(self, *, mock: bool, iface: str, video_source: str | int | None) -> None:
        with self.lock:
            self._close_locked()
            if mock:
                adapter = MockGo2Adapter(MockConfig(video_source=video_source))
                mode = "mock"
            else:
                adapter = UnitreeGo2EduAdapter(
                    UnitreeConnectionConfig(network_interface=iface, camera_device=video_source)
                )
                mode = "real"

            controller = Go2Controller(adapter)
            controller.connect()
            self.state = SessionState(
                controller=controller,
                agent=None,
                connected=True,
                mode=mode,
            )

    def close(self) -> None:
        with self.lock:
            self._close_locked()

    def _close_locked(self) -> None:
        if self.state.controller is not None:
            try:
                self.state.controller.close()
            except Exception:  # noqa: BLE001
                pass
        self.state = SessionState()

    def status(self) -> dict[str, Any]:
        with self.lock:
            return {
                "connected": self.state.connected,
                "mode": self.state.mode,
                "agent_ready": self.state.agent is not None,
            }

    def _get_controller(self) -> Go2Controller:
        with self.lock:
            if self.state.controller is None:
                raise RuntimeError("Robot is not connected.")
            return self.state.controller

    def _get_or_build_agent(
        self,
        *,
        vlm_backend: str,
        torch_model_id: str,
        torch_device: str,
        gguf_base_url: str,
        gguf_model: str,
    ) -> Go2InteractionAgent:
        with self.lock:
            if self.state.controller is None:
                raise RuntimeError("Robot is not connected.")

            if self.state.agent is not None:
                return self.state.agent

            vlm = build_vlm(
                vlm_backend,
                torch_model_id=torch_model_id,
                torch_device=torch_device,
                gguf_base_url=gguf_base_url,
                gguf_model=gguf_model,
            )

            class _WebVoice:
                def listen(self) -> str:
                    return ""

                def speak(self, text: str) -> None:
                    print(f"[WEB VOICE] {text}")

            self.state.agent = Go2InteractionAgent(controller=self.state.controller, vlm=vlm, voice=_WebVoice())
            return self.state.agent

    def action(self, action: str) -> str:
        controller = self._get_controller()
        action = action.strip().lower()

        if action == "stand_up":
            controller.stand_up()
            return "Standing up."
        if action == "stand_down":
            controller.stand_down()
            return "Standing down."
        if action == "recovery":
            controller.recovery_stand()
            return "Recovery stand."
        if action == "hello":
            controller.hello()
            return "Hello motion done."
        if action == "forward":
            controller.safe_walk(vx=0.3, duration_s=0.9)
            return "Moving forward."
        if action == "backward":
            controller.walk(vx=-0.26, duration_s=0.8)
            return "Moving backward."
        if action == "turn_left":
            controller.walk(vx=0.0, vyaw=0.6, duration_s=0.5)
            return "Turning left."
        if action == "turn_right":
            controller.walk(vx=0.0, vyaw=-0.6, duration_s=0.5)
            return "Turning right."
        if action == "stop":
            controller.walk(vx=0.0, duration_s=0.1)
            return "Stopped."
        if action == "oa_on":
            controller.set_obstacle_avoidance(True)
            return "Obstacle avoidance enabled."
        if action == "oa_off":
            controller.set_obstacle_avoidance(False)
            return "Obstacle avoidance disabled."
        raise ValueError(f"Unknown action: {action}")

    def run_random_walk_background(self, duration_s: float) -> None:
        controller = self._get_controller()

        def _job() -> None:
            run_random_walk(controller=controller, duration_s=duration_s)

        threading.Thread(target=_job, daemon=True).start()

    def run_look_at_me_background(
        self,
        *,
        timeout_s: float,
        vlm_backend: str,
        torch_model_id: str,
        torch_device: str,
        gguf_base_url: str,
        gguf_model: str,
    ) -> None:
        agent = self._get_or_build_agent(
            vlm_backend=vlm_backend,
            torch_model_id=torch_model_id,
            torch_device=torch_device,
            gguf_base_url=gguf_base_url,
            gguf_model=gguf_model,
        )

        def _job() -> None:
            agent.run_look_at_me_loop(timeout_s=timeout_s)

        threading.Thread(target=_job, daemon=True).start()

    def run_text_command(
        self,
        command: str,
        *,
        vlm_backend: str,
        torch_model_id: str,
        torch_device: str,
        gguf_base_url: str,
        gguf_model: str,
    ) -> dict[str, Any]:
        agent = self._get_or_build_agent(
            vlm_backend=vlm_backend,
            torch_model_id=torch_model_id,
            torch_device=torch_device,
            gguf_base_url=gguf_base_url,
            gguf_model=gguf_model,
        )
        done, reply = agent.handle_text_command(command)
        return {"done": done, "reply": reply}

    def ask_vlm(
        self,
        prompt: str,
        *,
        vlm_backend: str,
        torch_model_id: str,
        torch_device: str,
        gguf_base_url: str,
        gguf_model: str,
    ) -> str:
        agent = self._get_or_build_agent(
            vlm_backend=vlm_backend,
            torch_model_id=torch_model_id,
            torch_device=torch_device,
            gguf_base_url=gguf_base_url,
            gguf_model=gguf_model,
        )
        return agent.answer_scene_question(prompt)

    def frame_jpeg(self) -> bytes | None:
        controller = self._get_controller()
        frame = controller.grab_frame()
        if frame is None:
            return None
        ok, encoded = cv2.imencode(".jpg", frame)
        if not ok:
            return None
        return encoded.tobytes()


def _html_page() -> str:
    return """<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\" />
  <title>RobotPriv GO2 Demo GUI</title>
  <style>
    body { font-family: sans-serif; margin: 16px; max-width: 1100px; }
    section { border: 1px solid #ddd; border-radius: 8px; padding: 12px; margin: 10px 0; }
    .row { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }
    input, select, button { padding: 6px; }
    #log { white-space: pre-wrap; background: #f6f8fa; padding: 10px; min-height: 80px; }
    img { width: 480px; border: 1px solid #ddd; border-radius: 4px; }
  </style>
</head>
<body>
  <h2>RobotPriv GO2 Demo GUI</h2>
  <section>
    <h3>1) Connection & Preflight</h3>
    <div class=\"row\">
      <label><input id=\"mock\" type=\"checkbox\" checked /> Mock mode</label>
      <label>Interface <input id=\"iface\" value=\"eth0\" /></label>
      <label>Video source <input id=\"video\" value=\"0\" /></label>
      <button onclick=\"preflight()\">Run Preflight</button>
      <button onclick=\"connectRobot()\">Connect</button>
      <button onclick=\"disconnectRobot()\">Disconnect</button>
      <button onclick=\"refreshStatus()\">Refresh status</button>
    </div>
  </section>

  <section>
    <h3>2) Basic Motion</h3>
    <div class=\"row\">
      <button onclick=\"action('stand_up')\">Stand Up</button>
      <button onclick=\"action('stand_down')\">Stand Down</button>
      <button onclick=\"action('recovery')\">Recovery</button>
      <button onclick=\"action('hello')\">Hello</button>
      <button onclick=\"action('forward')\">Forward</button>
      <button onclick=\"action('backward')\">Backward</button>
      <button onclick=\"action('turn_left')\">Turn Left</button>
      <button onclick=\"action('turn_right')\">Turn Right</button>
      <button onclick=\"action('stop')\">Stop</button>
      <button onclick=\"action('oa_on')\">Obstacle On</button>
      <button onclick=\"action('oa_off')\">Obstacle Off</button>
    </div>
  </section>

  <section>
    <h3>3) Demo Features</h3>
    <div class=\"row\">
      <label>Random-walk seconds <input id=\"walk_duration\" value=\"20\" /></label>
      <button onclick=\"runRandomWalk()\">Start Random Walk</button>
      <label>Look-at-me seconds <input id=\"track_timeout\" value=\"15\" /></label>
      <button onclick=\"runLookAtMe()\">Start Look-at-me</button>
    </div>
  </section>

  <section>
    <h3>4) VLM + Voice-command (text simulation)</h3>
    <div class=\"row\">
      <label>VLM backend
        <select id=\"vlm_backend\">
          <option value=\"torch\">torch</option>
          <option value=\"gguf\">gguf</option>
        </select>
      </label>
      <label>Torch model <input id=\"torch_model\" value=\"HuggingFaceTB/SmolVLM-Instruct\" size=\"40\" /></label>
      <label>Device <input id=\"torch_device\" value=\"cpu\" /></label>
      <label>GGUF URL <input id=\"gguf_url\" value=\"http://127.0.0.1:8080/v1\" size=\"28\" /></label>
      <label>GGUF model <input id=\"gguf_model\" value=\"smolvlm\" /></label>
    </div>
    <div class=\"row\">
      <input id=\"voice_text\" size=\"60\" placeholder=\"Type command e.g. look at me / what do you see / forward\" />
      <button onclick=\"sendCommand()\">Send Command</button>
    </div>
    <div class=\"row\">
      <input id=\"vlm_prompt\" size=\"60\" value=\"Describe the scene briefly and mention people or obstacles.\" />
      <button onclick=\"askVlm()\">Ask VLM</button>
    </div>
  </section>

  <section>
    <h3>5) Camera Preview</h3>
    <img id=\"cam\" src=\"/api/frame.jpg\" alt=\"camera\" />
  </section>

  <section>
    <h3>Status / Log</h3>
    <div id=\"log\"></div>
  </section>

  <script>
    const log = (msg) => {
      const box = document.getElementById('log');
      box.textContent = `[${new Date().toLocaleTimeString()}] ${msg}\n` + box.textContent;
    };

    const cfg = () => ({
      mock: document.getElementById('mock').checked,
      iface: document.getElementById('iface').value,
      video_source: document.getElementById('video').value,
      vlm_backend: document.getElementById('vlm_backend').value,
      torch_model_id: document.getElementById('torch_model').value,
      torch_device: document.getElementById('torch_device').value,
      gguf_base_url: document.getElementById('gguf_url').value,
      gguf_model: document.getElementById('gguf_model').value,
    });

    async function post(url, data) {
      const r = await fetch(url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify(data || {})
      });
      const j = await r.json();
      if (!r.ok) throw new Error(j.error || JSON.stringify(j));
      return j;
    }

    async function preflight() {
      try {
        const j = await post('/api/preflight', {iface: document.getElementById('iface').value});
        log('Preflight: ' + JSON.stringify(j, null, 2));
      } catch (e) { log('Preflight failed: ' + e.message); }
    }

    async function connectRobot() {
      try {
        const j = await post('/api/connect', cfg());
        log(j.message);
      } catch (e) { log('Connect failed: ' + e.message); }
    }

    async function disconnectRobot() {
      try {
        const j = await post('/api/disconnect');
        log(j.message);
      } catch (e) { log('Disconnect failed: ' + e.message); }
    }

    async function refreshStatus() {
      try {
        const r = await fetch('/api/status');
        const j = await r.json();
        log('Status: ' + JSON.stringify(j));
      } catch (e) { log('Status failed: ' + e.message); }
    }

    async function action(name) {
      try {
        const j = await post('/api/action', {action: name});
        log(j.message);
      } catch (e) { log('Action failed: ' + e.message); }
    }

    async function runRandomWalk() {
      try {
        const duration = parseFloat(document.getElementById('walk_duration').value || '20');
        const j = await post('/api/random_walk', {duration_s: duration});
        log(j.message);
      } catch (e) { log('Random walk failed: ' + e.message); }
    }

    async function runLookAtMe() {
      try {
        const timeout = parseFloat(document.getElementById('track_timeout').value || '15');
        const j = await post('/api/look_at_me', {...cfg(), timeout_s: timeout});
        log(j.message);
      } catch (e) { log('Look-at-me failed: ' + e.message); }
    }

    async function sendCommand() {
      try {
        const text = document.getElementById('voice_text').value;
        const j = await post('/api/command', {...cfg(), command: text});
        log('Command reply: ' + j.reply);
      } catch (e) { log('Command failed: ' + e.message); }
    }

    async function askVlm() {
      try {
        const prompt = document.getElementById('vlm_prompt').value;
        const j = await post('/api/vlm_ask', {...cfg(), prompt: prompt});
        log('VLM: ' + j.answer);
      } catch (e) { log('VLM failed: ' + e.message); }
    }

    setInterval(() => {
      const cam = document.getElementById('cam');
      cam.src = '/api/frame.jpg?t=' + Date.now();
    }, 700);

    refreshStatus();
  </script>
</body>
</html>
"""


def create_app() -> Flask:
    app = Flask(__name__)
    session = RobotSession()

    @app.get("/")
    def index() -> Response:
        return Response(_html_page(), mimetype="text/html")

    @app.get("/api/status")
    def status() -> Response:
        return jsonify(session.status())

    @app.post("/api/preflight")
    def preflight() -> Response:
        payload = request.get_json(silent=True) or {}
        iface = str(payload.get("iface", "eth0")).strip() or "eth0"
        return jsonify(preflight_check(network_interface=iface))

    @app.post("/api/connect")
    def connect() -> Response:
        payload = request.get_json(silent=True) or {}
        mock = bool(payload.get("mock", False))
        iface = str(payload.get("iface", "eth0"))
        video_source = _parse_video_source(payload.get("video_source"))
        try:
            session.connect(mock=mock, iface=iface, video_source=video_source)
            return jsonify({"message": f"Connected ({'mock' if mock else 'real'}) on iface={iface}"})
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/disconnect")
    def disconnect() -> Response:
        session.close()
        return jsonify({"message": "Disconnected."})

    @app.post("/api/action")
    def action() -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            message = session.action(str(payload.get("action", "")))
            return jsonify({"message": message})
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/random_walk")
    def random_walk() -> Response:
        payload = request.get_json(silent=True) or {}
        duration_s = float(payload.get("duration_s", 20.0))
        try:
            session.run_random_walk_background(duration_s=duration_s)
            return jsonify({"message": f"Random-walk started for {duration_s:.1f}s."})
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/look_at_me")
    def look_at_me() -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            session.run_look_at_me_background(
                timeout_s=float(payload.get("timeout_s", 15.0)),
                vlm_backend=str(payload.get("vlm_backend", "torch")),
                torch_model_id=str(payload.get("torch_model_id", "HuggingFaceTB/SmolVLM-Instruct")),
                torch_device=str(payload.get("torch_device", "cpu")),
                gguf_base_url=str(payload.get("gguf_base_url", "http://127.0.0.1:8080/v1")),
                gguf_model=str(payload.get("gguf_model", "smolvlm")),
            )
            return jsonify({"message": "Look-at-me tracking started."})
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/command")
    def command() -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            result = session.run_text_command(
                command=str(payload.get("command", "")),
                vlm_backend=str(payload.get("vlm_backend", "torch")),
                torch_model_id=str(payload.get("torch_model_id", "HuggingFaceTB/SmolVLM-Instruct")),
                torch_device=str(payload.get("torch_device", "cpu")),
                gguf_base_url=str(payload.get("gguf_base_url", "http://127.0.0.1:8080/v1")),
                gguf_model=str(payload.get("gguf_model", "smolvlm")),
            )
            return jsonify(result)
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 400

    @app.post("/api/vlm_ask")
    def vlm_ask() -> Response:
        payload = request.get_json(silent=True) or {}
        try:
            answer = session.ask_vlm(
                prompt=str(payload.get("prompt", "Describe the scene briefly.")),
                vlm_backend=str(payload.get("vlm_backend", "torch")),
                torch_model_id=str(payload.get("torch_model_id", "HuggingFaceTB/SmolVLM-Instruct")),
                torch_device=str(payload.get("torch_device", "cpu")),
                gguf_base_url=str(payload.get("gguf_base_url", "http://127.0.0.1:8080/v1")),
                gguf_model=str(payload.get("gguf_model", "smolvlm")),
            )
            return jsonify({"answer": answer})
        except Exception as exc:  # noqa: BLE001
            return jsonify({"error": str(exc)}), 400

    @app.get("/api/frame.jpg")
    def frame() -> Response:
        try:
            data = session.frame_jpeg()
            if data is None:
                return Response(status=204)
            return Response(data, mimetype="image/jpeg")
        except Exception:
            return Response(status=204)

    @app.get("/healthz")
    def healthz() -> Response:
        return jsonify({"ok": True, "ts": time.time()})

    return app


def main() -> None:
    host = os.environ.get("ROBOTPRIV_WEB_HOST", "127.0.0.1")
    port = int(os.environ.get("ROBOTPRIV_WEB_PORT", "8787"))
    app = create_app()
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
