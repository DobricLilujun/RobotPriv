# RobotPriv

GO2 EDU interaction demos with:
- Motion wrappers over Unitree SDK2 (walk, stand-up/down, recovery, hello, safety wrappers, obstacle-avoidance switch)
- GO2 video ingestion
- SmolVLM support using either:
  - PyTorch model (`HuggingFaceTB/SmolVLM-Instruct`)
  - GGUF model served by `llama-server -hf ggml-org/SmolVLM-500M-Instruct-GGUF`
- Voice-command interaction and `"look at me"` face tracking

## Project layout

- `src/robotpriv/go2`: GO2 adapters (`UnitreeGo2EduAdapter`, `MockGo2Adapter`) and control primitives
- `src/robotpriv/vlm`: SmolVLM backends (`torch`, `gguf`)
- `src/robotpriv/audio`: voice IO (`WhisperVoiceIO`, stdin fallback)
- `src/robotpriv/interaction`: VLM + video + voice integration, face tracking
- `src/robotpriv/demos`: feature demos

## Install

```bash
pip install -e .
```

Optional extras:

```bash
pip install -e '.[torch-vlm]'
pip install -e '.[gguf-vlm]'
pip install -e '.[web]'
pip install -e '.[voice]'
```

## GO2 connection checklist (official quick-start aligned)

Before connecting to a real GO2 EDU, verify:

- Linux development machine (officially recommends Ubuntu 20.04/22.04)
- Install Unitree SDK2 Python (`unitree_sdk2py`) and dependencies
- PC network adapter and GO2 onboard computer are on subnet `192.168.123.x`
- GO2 default onboard IP is `192.168.123.161`
- Adapter IP must **not** be `192.168.123.161`
- Find the adapter name (e.g. `enx...`) and use it as `--iface`
- Basic connectivity check: `ping 192.168.123.161`

These checks are also available from the Web GUI `Run Preflight` button.

## Run demos

### Feature 1: random forward/backward walk + obstacle handling

Mock mode:

```bash
robotpriv-demo --mock --video-source 0 random-walk --duration 30
```

Real GO2 EDU:

```bash
robotpriv-demo --iface eth0 random-walk --duration 30
```

### Feature 2: voice `"look at me"` + face tracking + scene Q&A

PyTorch SmolVLM backend:

```bash
robotpriv-demo --mock --video-source 0 look-at-me --vlm-backend torch --voice stdin
```

Custom torch model/device:

```bash
robotpriv-demo --mock --video-source 0 look-at-me \
  --vlm-backend torch \
  --torch-model-id HuggingFaceTB/SmolVLM-Instruct \
  --torch-device cpu \
  --voice stdin
```

GGUF SmolVLM backend via `llama-server`:

```bash
llama-server -hf ggml-org/SmolVLM-500M-Instruct-GGUF
robotpriv-demo --mock --video-source 0 look-at-me \
  --vlm-backend gguf \
  --gguf-base-url http://127.0.0.1:8080/v1 \
  --gguf-model smolvlm \
  --voice stdin
```

For microphone input instead of stdin, use `--voice whisper` (requires `.[voice]` extras).
Supported voice commands include `look at me`, `what do you see`, `forward`, `backward`, `left`,
`right`, `stop`, `stand up`, `stand down`, `recovery`, `hello`, `quit`.

## Web GUI

Start web GUI:

```bash
robotpriv-web
```

Open browser: `http://127.0.0.1:8787`

The GUI provides:

- Preflight connectivity checks based on official GO2 quick-start docs
- Connect/disconnect (`mock` mode or real GO2 with `iface`)
- Basic motion controls (stand up/down, hello, forward/backward, turn, stop)
- Obstacle avoidance enable/disable
- Feature 1: random walk with obstacle handling
- Feature 2: `look at me` face tracking
- SmolVLM scene question answering (`torch` or `gguf`)
- Text command input for voice-command simulation (`look at me`, `what do you see`, etc.)

## GO2 EDU official-reference notes

See `src/robotpriv/docs/go2_official_notes.md` for the official source links used for API mapping and SDK Python-version details.
