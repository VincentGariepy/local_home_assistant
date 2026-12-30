# Local Home Assistant

Offline-first voice assistant for **Raspberry Pi 5 (4 GB RAM, Debian 13 aarch64, Python 3.12)** using a 2-process architecture (`llama-server` + Python voice runtime) with explicit spoken escalation to Gemini.

## Architecture & Stack

| Layer | Implementation | Notes |
| --- | --- | --- |
| Audio I/O | **ReSpeaker Lite** (`audio/device.py`, `audio/output.py`) | 16 kHz stereo capture (ch 0), 1280-sample (80 ms) chunks, playback arbitration, software mic gating & wake-word alarm mute |
| Wake Words | **openWakeWord** (`audio/wake_word.py`) | `hey_jarvis_v0.1` (`neutral`, threshold `0.7`), `hey_babe` (`sassy`, threshold `0.1`) |
| Speech-to-Text | **Moonshine v2 Small** (`audio/stt.py`) | Streaming English (`SMALL_STREAMING` via `moonshine-voice`) |
| Local LLM | **LFM3-1.7B-Q8_0** via `llama-server` (`127.0.0.1:8080`) | `-c 4096 -np 1 -t 3 -fa on -ctk q8_0 -ctv q8_0 --jinja --reasoning-format auto` |
| Cloud LLM | **Gemini** (`gemini-helium`, native REST SSE) | `thinking_level: LOW`, automatic fallback to local on timeout/offline |
| Text-to-Speech | **`ptts`** default / optional **`Kokoro`** (`audio/tts.py`) | Streaming clause synthesis (`Freya` neutral / `Zoey` sassy, 24 kHz, 1 thread) |
| Direct Tools (9) | `tools/` | `add_timer`, `list_timers`, `delete_timer`, `get_weather`, `get_route`, `web_search`, `calculate`, `get_current_time`, `end_chat` |
| Telemetry | `core/telemetry.py`, `core/reporting.py` | Buffered in `/dev/shm/local_home_assistant`, flushed every 30 s to `logs/` |

## Setup

1. **Provision the Pi 5 environment** (installs apt deps, Python 3.12 `.venv` via `uv`, `openwakeword==0.6.0 --no-deps`, wake-word ONNX models, compiles `vendor/llama.cpp`, and checks ONNX import order):

   ```bash
   ./scripts/setup_pi.sh --apply-sysctl
   ```

2. **Place the local GGUF model** at `models/llm/LFM3-1.7B-Q8_0.gguf`.

3. **Create `.env`** in the repository root with your API keys and saved addresses (put comments on their own lines — `systemd` `EnvironmentFile=` treats inline `#` characters as part of the value):

   ```dotenv
   # Gemini API key (or GEMINI_API_KEY / GOOGLE_API_KEY)
   GOOGLE_AI_KEY=...
   # Google Weather, Geocoding & Routes APIs
   GOOGLE_MAPS_KEY=...
   # Brave Search API
   BRAVE_API_KEY=...
   # Gmail app password for --email / --monthly-email
   GMAIL_VGARIEPY339_APP_PASSWORD=...

   # Saved location keys (matched by config/settings.yaml addresses prefix/suffix)
   GOOGLE_API_HOME_ADDRESS="123 Main St, City, Province"
   GOOGLE_API_CHANTAL_ADDRESS="..."
   GOOGLE_API_OLIVIA_ADDRESS="..."
   ```

4. **Pre-generate cached greeting, filler, and notice WAV clips** (avoids synthesis latency on wake/tool cues):

   ```bash
   .venv/bin/python scripts/generate_fillers.py
   # Preview without writing: .venv/bin/python scripts/generate_fillers.py --dry-run
   # Regenerate all clips:    .venv/bin/python scripts/generate_fillers.py --force
   ```

5. **Warm up the Moonshine STT model cache** while online before enabling `HF_HUB_OFFLINE=1` under `systemd`:

   ```bash
   .venv/bin/python -c 'from core.config import load_config; from audio.stt import MoonshineSTT; MoonshineSTT(load_config().stt).close()'
   ```

## CLI Usage

```bash
# Voice daemon mode (ReSpeaker Lite + wake words + Moonshine + TTS; co-hosts Web UI on 127.0.0.1:8090)
.venv/bin/python main.py
# Voice daemon without co-hosted Web UI:
.venv/bin/python main.py --no-web

# Standalone mobile web UI (no audio hardware required)
.venv/bin/python main.py --web --tone neutral --backend hybrid

# Interactive console chat (supports /tone, /backend, /stats, /reset, /help, /quit)
.venv/bin/python main.py --text --tone neutral --backend hybrid --dev

# Telemetry & cost report (optional date range and SMTP email)
.venv/bin/python main.py --stats
.venv/bin/python main.py --stats --from-date 2026-01-01 --to-date 2026-02-01 --email

# Monthly production report (idempotent per month; used by systemd timer)
.venv/bin/python main.py --monthly-email
```

Key flags:
- `--text` (`--no_audio`): run interactive console transport instead of voice.
- `--web`: run standalone mobile web UI server (`config/settings.yaml` `web:` section).
- `--no-web`: disable the co-hosted web UI when running in voice mode.
- `--tone {neutral,sassy}`: persona tone for `--text` or `--web` mode (voice mode picks tone from the wake word).
- `--backend {hybrid,local,gemini}`: routing override (default `hybrid`).
- `--dev`: write logs and telemetry to `logs/dev_*` so tests do not pollute production metrics.
- `--debug`: enable verbose `DEBUG` logging.
- `--stats`, `--from-date`, `--to-date`, `--email`, `--monthly-email`: reporting commands.

### Quick Launcher (`lha`)

Install `scripts/lha` on your `PATH` from the repository root to run any mode from any directory with automatic `llama-server` startup/reuse:

```bash
mkdir -p ~/.local/bin
ln -sf "$(pwd)/scripts/lha" ~/.local/bin/lha
```

| Command | Equivalent | `llama-server` |
| --- | --- | --- |
| `lha dev-mobile` | `main.py --web --dev --debug` | Auto-start / reuse |
| `lha dev-all` | `main.py --dev --debug` | Auto-start / reuse |
| `lha dev-voice` | `main.py --no-web --dev --debug` | Auto-start / reuse |
| `lha dev-text` | `main.py --text --dev --debug` | Auto-start / reuse |
| `lha prod-mobile` | `main.py --web` | Auto-start / reuse |
| `lha prod-all` | `main.py` | Auto-start / reuse |
| `lha prod-voice` | `main.py --no-web` | Auto-start / reuse |
| `lha stats` | `main.py --stats` | Skipped |
| `lha dev-stats` | `main.py --stats --dev` | Skipped |
| `lha soak` | `benchmarks/bench_soak.py --turns 10` | Auto-start / reuse |
| `lha help` | Print usage & modes | Skipped |

Extra flags are forwarded verbatim (e.g., `lha dev-text --backend gemini`, `lha stats --email`, `lha soak --turns 5 --skip-voice-models`). If `llama-server` is already running on `127.0.0.1:8080`, `lha` reuses it (or waits for it if it is still loading with `HTTP 503`) without stopping it on exit; otherwise it starts one with the locked `deploy/llama-server.service` flags (model overridable via `LHA_MODEL`, log via `LHA_LLAMA_LOG`) and stops it on exit. Passing `--backend gemini` or `--help` skips `llama-server`.

## Spoken Routing Cues

In `hybrid` mode (`core/routing.py`):
- **Default (Local Balanced):** runs locally on `LFM3-1.7B` with thinking disabled.
- **Local Quality (Tier 3):** lead or trail with *"think carefully"*, *"take your time"*, or *"think hard"* to enable local reasoning (`120`-token budget, `18 s` watchdog).
- **Cloud Escalation (Tier 4):** lead or trail with *"ask Gemini ..."* or *"use Gemini ..."* to route to `gemini-helium` (falls back to local if offline).
- **Gemini Replay:** say *"ask Gemini instead"*, *"try Gemini instead"*, *"ask Gemini that instead"*, or *"use Gemini for that"* to re-run the previous non-mutating turn on Gemini.
- **Stop / Cancel:** say *"stop"*, *"shut up"*, *"be quiet"*, or *"quiet"* to cancel and end the session.

## Mobile Web UI & Tailscale iOS Setup

The zero-build mobile PWA (`transports/web_ui/`) runs standalone (`main.py --web`) or co-hosted with voice mode (`web.enabled: true` in `config/settings.yaml`, default `127.0.0.1:8090`; disable per run with `--no-web`).

Expose the loopback server privately to your phone over HTTPS with **Tailscale Serve**:

```bash
curl -fsSL https://tailscale.com/install.sh | sh
sudo tailscale up
sudo tailscale serve --bg 8090
```

> **Security warning:** **NEVER** use `tailscale funnel`. Funnel exposes the unauthenticated local assistant UI to the public internet, whereas `tailscale serve` restricts access strictly to devices on your private tailnet.

**Zero-battery-drain iOS Shortcut setup:**
1. Pick a dedicated secondary iOS browser (e.g., Firefox or Brave) solely for the assistant UI.
2. Create an Apple Shortcut (e.g., **Home Assistant**) added to your Home Screen:
   - **Tailscale → Connect**
   - **Open URL** `https://<pi-hostname>.<tailnet>.ts.net` in your dedicated secondary browser.
3. Add a **Shortcuts → Automation → Personal Automation** (*Run Immediately*, *Notify When Run: Off*):
   - Trigger: **App → When [Dedicated Browser] Is Closed**
   - Action: **Tailscale → Disconnect** (prevents background VPN battery drain).

## systemd Deployment

Install the sysctl tuning, services, and monthly email timer from `deploy/`:

```bash
sudo cp deploy/99-local-assistant.conf /etc/sysctl.d/
sudo sysctl -p /etc/sysctl.d/99-local-assistant.conf

sudo cp deploy/llama-server.service \
        deploy/assistant.service \
        deploy/monthly-report.service \
        deploy/monthly-report.timer \
        /etc/systemd/system/

sudo systemctl daemon-reload
sudo systemctl enable --now llama-server.service assistant.service monthly-report.timer
```

Useful operations:

```bash
systemctl status llama-server.service assistant.service monthly-report.timer
journalctl -u assistant.service -u llama-server.service -f
systemctl list-timers monthly-report.timer
```

`llama-server.service` runs with `OOMScoreAdjust=-500` and blocks dependent units via `ExecStartPost` until `/health` returns HTTP 200. `assistant.service` uses `Type=notify` with `WatchdogSec=30` (`HF_HUB_OFFLINE=1`, `SupplementaryGroups=audio`).

## Testing & Benchmarks

```bash
# Static checks & unit test suite
.venv/bin/ruff check .
.venv/bin/mypy audio core tools transports benchmarks scripts tests main.py
.venv/bin/pytest -q

# Component benchmarks
.venv/bin/python benchmarks/bench_llm.py
.venv/bin/python benchmarks/bench_gemini.py
.venv/bin/python benchmarks/bench_stt.py --mode one-breath
.venv/bin/python benchmarks/bench_tts.py

# 2-process Pi 5 co-tenancy soak (loads WakeWord + Moonshine + TTS + runs LLM/TTS turns)
.venv/bin/python benchmarks/bench_soak.py --turns 10
# Text-only soak without loading voice models:
.venv/bin/python benchmarks/bench_soak.py --turns 10 --skip-voice-models
```
