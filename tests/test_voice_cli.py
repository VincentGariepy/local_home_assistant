from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Literal, Self

import httpx
import pytest
import yaml

import audio.device
import audio.output
import audio.stt
import audio.tts
import audio.wake_word
import main as main_mod
import transports.voice
import transports.voice_io
import transports.voice_support
from core import config as cfg_mod
from core.config import AddressesConfig, AppConfig, PromptsConfig, TelemetryConfig
from core.engine import BackendMode
from main import (
    CliArgs,
    RuntimeBundle,
    anchor_config_paths,
    build_runtime,
    main,
    parse_args,
    run_voice_cli,
)
from transports.console import OutputFn

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _cfg_in_tmp(tmp_path: Path, *, tts_engine: Literal["ptts", "kokoro"] = "ptts") -> AppConfig:
    base = cfg_mod.load_config()
    tel = TelemetryConfig(
        str(tmp_path / "logs"), str(tmp_path / "tmpfs"), 60.0,
        "bot@example.com", "owner@example.com",
    )
    tts = base.tts
    if tts_engine == "kokoro":
        tts = replace(tts, engine="kokoro", voices={"neutral": "0", "sassy": "1"})
    return anchor_config_paths(
        replace(base, telemetry=tel, tts=tts, web=replace(base.web, enabled=False))
    )


class _TrackedRuntimeBundle(RuntimeBundle):
    def __init__(self, base: RuntimeBundle, events: list[str]) -> None:
        super().__init__(
            base.engine, base.sessions, base.timers,
            base.registry, base.telemetry, base.http_client,
        )
        self._events = events

    async def aclose(self) -> None:
        self._events.append("runtime.aclose")
        await super().aclose()


class _CtxStub:
    def __init__(
        self,
        label: str,
        events: list[str],
        *,
        healthy: bool = True,
        enter_error: Exception | None = None,
    ) -> None:
        self._label = label
        self._events = events
        self.is_healthy = healthy
        self._enter_error = enter_error

    def __enter__(self) -> Self:
        if self._enter_error is not None:
            raise self._enter_error
        self._events.append(f"{self._label}.enter")
        return self

    def __exit__(
        self, _t: type[BaseException] | None, _v: BaseException | None, _tb: TracebackType | None
    ) -> None:
        self.is_healthy = False
        self._events.append(f"{self._label}.exit")


class _FakeTTS:
    def __init__(self, events: list[str], on_warmup: Callable[[], None] | None = None) -> None:
        self._events = events
        self._on_warmup = on_warmup

    def warmup(self, _text: str = "Ready.") -> None:
        self._events.append("tts.warmup")
        if self._on_warmup is not None:
            self._on_warmup()


class _FakeVoiceIO:
    def __init__(
        self, _cfg: AppConfig, device: _CtxStub, _arb: object,
        _wake: object, _stt: object, _tts: object,
    ) -> None:
        self._device = device

    @property
    def is_healthy(self) -> bool:
        return self._device.is_healthy


class _PassthroughStub:
    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs


@dataclass(frozen=True, slots=True)
class _FillerRecord:
    fillers_dir: Path
    max_clause_chars: int


@dataclass(slots=True)
class _TransportRecord:
    session_id: str
    backend: BackendMode
    stop_event: asyncio.Event | None


@dataclass(slots=True)
class _VoiceHarness:
    events: list[str]
    handlers: dict[int, Callable[[], None]]
    kokoro_dirs: list[Path | None]
    fillers: list[_FillerRecord]
    transports: list[_TransportRecord]


def _install_voice_stubs(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_warmup: Callable[[dict[int, Callable[[], None]]], None] | None = None,
    signals_supported: bool = True,
    device_healthy: bool = True,
    device_enter_error: Exception | None = None,
) -> _VoiceHarness:
    harness = _VoiceHarness([], {}, [], [], [])
    orig_build_runtime = build_runtime
    loop = asyncio.get_running_loop()

    def add_sig(sig: int, callback: Callable[[], None]) -> None:
        if not signals_supported:
            raise NotImplementedError("signals unavailable")
        harness.events.append(f"sig.add:{signal.Signals(sig).name}")
        harness.handlers[sig] = callback

    def remove_sig(sig: int) -> bool:
        harness.events.append(f"sig.remove:{signal.Signals(sig).name}")
        return harness.handlers.pop(sig, None) is not None

    def make_runtime(
        cfg: AppConfig, prompts: PromptsConfig, addresses: AddressesConfig, *,
        dev: bool = False, http_client: httpx.AsyncClient | None = None,
    ) -> RuntimeBundle:
        base = orig_build_runtime(cfg, prompts, addresses, dev=dev, http_client=http_client)
        return _TrackedRuntimeBundle(base, harness.events)

    def make_stt(_cfg: cfg_mod.STTConfig) -> _CtxStub:
        return _CtxStub("stt", harness.events)

    def make_device(_cfg: cfg_mod.AudioConfig) -> _CtxStub:
        return _CtxStub(
            "device", harness.events, healthy=device_healthy, enter_error=device_enter_error
        )

    def make_tts(_cfg: cfg_mod.TTSConfig, *, kokoro_dir: Path | None = None) -> _FakeTTS:
        harness.kokoro_dirs.append(kokoro_dir)

        def hook() -> None:
            if on_warmup is not None:
                on_warmup(harness.handlers)

        return _FakeTTS(harness.events, hook)

    def make_fillers(
        _arb: object, _tts: object, _prompts: PromptsConfig, fillers_dir: Path, *,
        max_clause_chars: int = 150,
    ) -> _FillerRecord:
        rec = _FillerRecord(fillers_dir, max_clause_chars)
        harness.fillers.append(rec)
        return rec

    class _FakeTransport:
        def __init__(
            self, _cfg: AppConfig, _eng: object, _timers: object, _vio: object,
            _fillers: object, _arb: object, _notifier: object, *,
            session_id: str = "local", backend: BackendMode = "hybrid",
        ) -> None:
            self._rec = _TransportRecord(session_id, backend, None)
            harness.transports.append(self._rec)

        async def run(self, *, stop_event: asyncio.Event | None = None) -> None:
            self._rec.stop_event = stop_event
            harness.events.append("transport.run")

    monkeypatch.setattr(loop, "add_signal_handler", add_sig)
    monkeypatch.setattr(loop, "remove_signal_handler", remove_sig)
    monkeypatch.setattr(main_mod, "build_runtime", make_runtime)
    monkeypatch.setattr(audio.stt, "MoonshineSTT", make_stt)
    monkeypatch.setattr(audio.device, "AudioDevice", make_device)
    monkeypatch.setattr(audio.tts, "create_tts_engine", make_tts)
    monkeypatch.setattr(audio.output, "AudioOutputArbitrator", _PassthroughStub)
    monkeypatch.setattr(audio.wake_word, "WakeWordDetector", _PassthroughStub)
    monkeypatch.setattr(transports.voice_io, "VoiceIO", _FakeVoiceIO)
    monkeypatch.setattr(transports.voice_support, "FillerPlayer", make_fillers)
    monkeypatch.setattr(transports.voice_support, "SystemdNotifier", _PassthroughStub)
    monkeypatch.setattr(transports.voice, "VoiceTransport", _FakeTransport)
    return harness


def test_anchor_config_paths_relative_and_absolute(tmp_path: Path) -> None:
    cfg = replace(cfg_mod.load_config(), telemetry=replace(
        cfg_mod.load_config().telemetry, tmpfs_dir="tmpfs_rel"
    ))
    root = tmp_path / "repo"
    anchored = anchor_config_paths(cfg, root=root)

    assert anchored.audio.alarm_sound_path == str(root / cfg.audio.alarm_sound_path)
    assert anchored.audio.fillers_dir == str(root / cfg.audio.fillers_dir)
    assert anchored.wake_words.models_dir == str(root / cfg.wake_words.models_dir)
    assert anchored.telemetry.logs_dir == str(root / cfg.telemetry.logs_dir)
    assert anchored.telemetry.tmpfs_dir == str(root / "tmpfs_rel")
    for orig, updated in zip(cfg.wake_words.entries, anchored.wake_words.entries, strict=True):
        assert updated.model_path == str(root / orig.model_path)

    abs_alarm, abs_fillers = str(tmp_path / "custom.wav"), str(tmp_path / "fillers")
    abs_models, abs_entry_0 = str(tmp_path / "ww"), str(tmp_path / "ww/hey_jarvis_v0.1.onnx")
    abs_logs, abs_tmpfs = str(tmp_path / "logs"), str(tmp_path / "tmpfs")
    mixed = replace(
        cfg,
        audio=replace(cfg.audio, alarm_sound_path=abs_alarm, fillers_dir=abs_fillers),
        wake_words=replace(
            cfg.wake_words,
            models_dir=abs_models,
            entries=(
                replace(cfg.wake_words.entries[0], model_path=abs_entry_0),
                cfg.wake_words.entries[1],
            ),
        ),
        telemetry=replace(cfg.telemetry, logs_dir=abs_logs, tmpfs_dir=abs_tmpfs),
    )
    other_root = tmp_path / "other"
    reanchored = anchor_config_paths(mixed, root=other_root)
    assert reanchored.audio.alarm_sound_path == abs_alarm
    assert reanchored.audio.fillers_dir == abs_fillers
    assert reanchored.wake_words.models_dir == abs_models
    assert reanchored.wake_words.entries[0].model_path == abs_entry_0
    assert reanchored.wake_words.entries[1].model_path == str(
        other_root / cfg.wake_words.entries[1].model_path
    )
    assert reanchored.telemetry.logs_dir == abs_logs
    assert reanchored.telemetry.tmpfs_dir == abs_tmpfs


def test_parse_args_rejects_tone_without_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert parse_args([]).tone == "neutral"
    with pytest.raises(SystemExit):
        parse_args(["--tone", "sassy"])
    assert "--tone requires --text" in capsys.readouterr().err


def test_main_import_lazy_audio_isolation(tmp_path: Path) -> None:
    script = (
        "import json, sys, main\n"
        "forbidden = (\n"
        "    'aiohttp', 'audio', 'onnxruntime', 'pyaudio', 'soxr', 'moonshine_voice',\n"
        "    'sherpa_onnx', 'ptts', 'openwakeword', 'transports.voice', 'transports.web',\n"
        ")\n"
        "loaded = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m.startswith('transports.voice_') or any(\n"
        "        m == p or m.startswith(p + '.') for p in forbidden\n"
        "    )\n"
        ")\n"
        "print(json.dumps(loaded))\n"
    )
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT))
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=True,
    )
    assert json.loads(proc.stdout) == []


async def test_run_voice_cli_lifecycle_lifo_teardown_and_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = _install_voice_stubs(monkeypatch)
    cfg = _cfg_in_tmp(tmp_path, tts_engine="kokoro")
    out: list[str] = []

    def fail_connect(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/tokenize":
            harness.events.append("tokenize.request")
        raise httpx.ConnectError("connection refused")

    code = await run_voice_cli(
        parse_args(["--session-id", "kitchen", "--backend", "local", "--dev"]),
        cfg, cfg_mod.load_prompts(), output_fn=out.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(fail_connect)),
    )
    assert code == 0
    assert harness.events == [
        "sig.add:SIGINT", "sig.add:SIGTERM", "stt.enter",
        "tts.warmup", "tokenize.request", "device.enter", "transport.run",
        "device.exit", "stt.exit", "runtime.aclose",
        "sig.remove:SIGINT", "sig.remove:SIGTERM",
    ]
    assert harness.kokoro_dirs == [_REPO_ROOT / audio.tts.DEFAULT_KOKORO_DIR]
    assert harness.fillers == [_FillerRecord(Path(cfg.audio.fillers_dir), cfg.tts.max_clause_chars)]
    assert harness.transports[0].session_id == "kitchen"
    assert harness.transports[0].backend == "local"
    assert harness.transports[0].stop_event is not None
    assert "not reachable yet" in "".join(out)

    gemini_harness = _install_voice_stubs(monkeypatch, signals_supported=False)
    gemini_out: list[str] = []

    def fail_gemini_probe(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    gemini_code = await run_voice_cli(
        parse_args(["--backend", "gemini"]),
        _cfg_in_tmp(tmp_path / "gem", tts_engine="ptts"),
        cfg_mod.load_prompts(), output_fn=gemini_out.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(fail_gemini_probe)),
    )
    assert gemini_code == 0
    assert gemini_out == []
    assert gemini_harness.kokoro_dirs == [None]
    assert not any(ev.startswith("sig.") for ev in gemini_harness.events)


async def test_run_voice_cli_unhealthy_exit_and_partial_startup_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unhealthy = _install_voice_stubs(monkeypatch, device_healthy=False)
    unhealthy_out: list[str] = []

    def ok_llama(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(
            200, content=b'data: {"choices":[{"delta":{"content":"."}}]}\n\ndata: [DONE]\n\n'
        )

    code = await run_voice_cli(
        parse_args([]), _cfg_in_tmp(tmp_path / "unhealthy"), cfg_mod.load_prompts(),
        output_fn=unhealthy_out.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(ok_llama)),
    )
    assert code == 1
    assert unhealthy_out == []
    assert unhealthy.events == [
        "sig.add:SIGINT", "sig.add:SIGTERM", "stt.enter", "tts.warmup",
        "device.enter", "transport.run", "device.exit", "stt.exit", "runtime.aclose",
        "sig.remove:SIGINT", "sig.remove:SIGTERM",
    ]

    failing = _install_voice_stubs(
        monkeypatch, device_enter_error=OSError("ReSpeaker Lite not found")
    )
    failing_out: list[str] = []
    with pytest.raises(OSError, match="ReSpeaker Lite not found"):
        await run_voice_cli(
            parse_args([]), _cfg_in_tmp(tmp_path / "fail_open"), cfg_mod.load_prompts(),
            output_fn=failing_out.append,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(ok_llama)),
        )
    assert failing_out == []
    assert failing.transports == []
    assert failing.events == [
        "sig.add:SIGINT", "sig.add:SIGTERM", "stt.enter", "tts.warmup",
        "stt.exit", "runtime.aclose", "sig.remove:SIGINT", "sig.remove:SIGTERM",
    ]


async def test_run_voice_cli_sigterm_during_warmup_skips_device_and_transport(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loop = asyncio.get_running_loop()

    def trigger_sigterm(handlers: dict[int, Callable[[], None]]) -> None:
        loop.call_soon_threadsafe(handlers[signal.SIGTERM])

    harness = _install_voice_stubs(monkeypatch, on_warmup=trigger_sigterm)
    out: list[str] = []

    def ok_llama(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/tokenize":
            harness.events.append("tokenize.request")
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        return httpx.Response(
            200, content=b'data: {"choices":[{"delta":{"content":"."}}]}\n\ndata: [DONE]\n\n'
        )

    code = await run_voice_cli(
        parse_args([]), _cfg_in_tmp(tmp_path), cfg_mod.load_prompts(),
        output_fn=out.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(ok_llama)),
    )
    assert code == 0
    assert out == []
    assert harness.transports == []
    assert harness.events == [
        "sig.add:SIGINT", "sig.add:SIGTERM", "stt.enter", "tts.warmup",
        "stt.exit", "runtime.aclose", "sig.remove:SIGINT", "sig.remove:SIGTERM",
    ]

    prefix_harness = _install_voice_stubs(monkeypatch)
    prefix_out: list[str] = []
    never = asyncio.Event()

    async def stalled_tokenize(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/tokenize":
            prefix_harness.events.append("tokenize.request")
            prefix_harness.handlers[signal.SIGTERM]()
            await never.wait()
        return httpx.Response(200, json={"tokens": [1, 2, 3]})

    prefix_code = await run_voice_cli(
        parse_args([]), _cfg_in_tmp(tmp_path / "prefix_sigterm"), cfg_mod.load_prompts(),
        output_fn=prefix_out.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(stalled_tokenize)),
    )
    assert prefix_code == 0
    assert prefix_out == []
    assert prefix_harness.transports == []
    assert prefix_harness.events == [
        "sig.add:SIGINT", "sig.add:SIGTERM", "stt.enter", "tts.warmup",
        "tokenize.request", "stt.exit", "runtime.aclose",
        "sig.remove:SIGINT", "sig.remove:SIGTERM",
    ]


def test_main_voice_keyboard_interrupt_returns_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def raise_interrupt(
        _args: CliArgs, _cfg: AppConfig, _prompts: PromptsConfig, *,
        output_fn: OutputFn | None = None, http_client: httpx.AsyncClient | None = None,
    ) -> int:
        del output_fn, http_client
        raise KeyboardInterrupt

    monkeypatch.setattr(main_mod, "run_voice_cli", raise_interrupt)
    raw: object = yaml.safe_load((_REPO_ROOT / "config/settings.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    tel = raw.get("telemetry")
    assert isinstance(tel, dict)
    tel["logs_dir"] = str(tmp_path / "logs")
    tel["tmpfs_dir"] = str(tmp_path / "tmpfs")
    cfg_path = tmp_path / "settings.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    out: list[str] = []
    assert main(["--config", str(cfg_path)], output_fn=out.append, dotenv_path=None) == 0
    assert out == ["\n"]
