from __future__ import annotations

import asyncio
import json
import signal
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx
import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer

import audio.device
import audio.output
import audio.stt
import audio.tts
import audio.wake_word
import main as main_mod
import transports.voice
import transports.voice_io
import transports.voice_support
import transports.web
from core import config as cfg_mod
from core.config import AddressesConfig, AppConfig, PromptsConfig, TelemetryConfig, Tone, WebConfig
from core.engine import BackendMode
from core.reporting import ModelCost, load_model_costs
from core.telemetry import PiHealth, read_pi_health
from main import (
    DEFAULT_WEB_UI_DIR,
    CliArgs,
    RuntimeBundle,
    anchor_config_paths,
    build_runtime,
    main,
    parse_args,
    run_voice_cli,
    run_web_cli,
)
from tools.timer_tool import TimerManager
from transports.console import OutputFn
from transports.web import (
    WebEngineProtocol,
    WebSessionStoreProtocol,
    WebTimerStoreProtocol,
    WebTransport,
)


def _ok_llama(req: httpx.Request) -> httpx.Response:
    if req.url.path == "/tokenize":
        return httpx.Response(200, json={"tokens": [1, 2]})
    return httpx.Response(
        200, content=b'data: {"choices":[{"delta":{"content":"."}}]}\n\ndata: [DONE]\n\n'
    )


def _cfg_in_tmp(tmp_path: Path, *, web_enabled: bool = True) -> AppConfig:
    base = cfg_mod.load_config()
    tel = TelemetryConfig(
        str(tmp_path / "logs"), str(tmp_path / "tmpfs"), 60.0,
        "bot@example.com", "owner@example.com",
    )
    return anchor_config_paths(
        replace(base, telemetry=tel, web=replace(base.web, enabled=web_enabled))
    )


class _TrackedRuntime(RuntimeBundle):
    def __init__(self, base: RuntimeBundle, events: list[str]) -> None:
        super().__init__(
            base.engine, base.sessions, base.timers,
            base.registry, base.telemetry, base.http_client,
        )
        self._events = events

    async def aclose(self) -> None:
        self._events.append("runtime.aclose")
        await super().aclose()


@dataclass(slots=True)
class _WebRecord:
    cfg: WebConfig
    static_dir: Path | None
    default_tone: Tone
    default_backend: BackendMode
    stats_fn: Callable[[], str]


class _FakeWebTransport:
    def __init__(
        self,
        events: list[str],
        records: list[_WebRecord],
        cfg: WebConfig,
        _eng: WebEngineProtocol,
        _sess: WebSessionStoreProtocol,
        _tim: WebTimerStoreProtocol,
        *,
        stats_fn: Callable[[], str],
        health_fn: Callable[[], PiHealth] = read_pi_health,
        static_dir: Path | None = None,
        default_tone: Tone = "neutral",
        default_backend: BackendMode = "hybrid",
        on_start: Callable[[], None] | None = None,
        start_error: Exception | None = None,
    ) -> None:
        del health_fn
        self._events = events
        self._on_start = on_start
        self._start_error = start_error
        records.append(_WebRecord(cfg, static_dir, default_tone, default_backend, stats_fn))

    async def start(self) -> None:
        self._events.append("web.start")
        if self._start_error is not None:
            raise self._start_error
        if self._on_start is not None:
            self._on_start()

    async def close(self) -> None:
        self._events.append("web.close")


class _CtxStub:
    def __init__(self, label: str, events: list[str], *, healthy: bool = True) -> None:
        self._label = label
        self._events = events
        self.is_healthy = healthy

    def __enter__(self) -> Self:
        self._events.append(f"{self._label}.enter")
        return self

    def __exit__(
        self, _t: type[BaseException] | None, _v: BaseException | None, _tb: TracebackType | None
    ) -> None:
        self.is_healthy = False
        self._events.append(f"{self._label}.exit")


class _Passthrough:
    def __init__(self, *args: object, **kwargs: object) -> None:
        del args, kwargs

    def warmup(self, _text: str = "Ready.") -> None:
        pass


class _FakeVoiceIO:
    def __init__(
        self, _c: AppConfig, dev: _CtxStub, _a: object, _w: object, _s: object, _t: object
    ) -> None:
        self._dev = dev

    @property
    def is_healthy(self) -> bool:
        return self._dev.is_healthy


def _patch_signals(
    monkeypatch: pytest.MonkeyPatch, events: list[str]
) -> dict[int, Callable[[], None]]:
    handlers: dict[int, Callable[[], None]] = {}
    loop = asyncio.get_running_loop()

    def add_sig(sig: int, cb: Callable[[], None]) -> None:
        events.append(f"sig.add:{signal.Signals(sig).name}")
        handlers[sig] = cb

    def remove_sig(sig: int) -> bool:
        events.append(f"sig.remove:{signal.Signals(sig).name}")
        return handlers.pop(sig, None) is not None

    monkeypatch.setattr(loop, "add_signal_handler", add_sig)
    monkeypatch.setattr(loop, "remove_signal_handler", remove_sig)
    return handlers


def _patch_web(
    monkeypatch: pytest.MonkeyPatch,
    events: list[str],
    records: list[_WebRecord],
    *,
    on_start: Callable[[], None] | None = None,
    start_error: Exception | None = None,
) -> None:
    def make_web(
        cfg: WebConfig, eng: WebEngineProtocol, sess: WebSessionStoreProtocol,
        tim: WebTimerStoreProtocol, *, stats_fn: Callable[[], str],
        health_fn: Callable[[], PiHealth] = read_pi_health, static_dir: Path | None = None,
        default_tone: Tone = "neutral", default_backend: BackendMode = "hybrid",
    ) -> _FakeWebTransport:
        return _FakeWebTransport(
            events, records, cfg, eng, sess, tim, stats_fn=stats_fn, health_fn=health_fn,
            static_dir=static_dir, default_tone=default_tone, default_backend=default_backend,
            on_start=on_start, start_error=start_error,
        )

    monkeypatch.setattr(transports.web, "WebTransport", make_web)


def _stub_voice_and_web(
    monkeypatch: pytest.MonkeyPatch,
    *,
    device_healthy: bool = True,
    voice_error: Exception | None = None,
    web_start_error: Exception | None = None,
) -> tuple[list[str], list[_WebRecord]]:
    events: list[str] = []
    records: list[_WebRecord] = []
    orig_build_runtime = build_runtime

    def make_runtime(
        cfg: AppConfig, prompts: PromptsConfig, addresses: AddressesConfig, *,
        dev: bool = False, http_client: httpx.AsyncClient | None = None,
    ) -> RuntimeBundle:
        base = orig_build_runtime(cfg, prompts, addresses, dev=dev, http_client=http_client)
        return _TrackedRuntime(base, events)

    class _FakeVoiceTransport:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs

        async def run(self, *, stop_event: asyncio.Event | None = None) -> None:
            del stop_event
            events.append("voice.run")
            if voice_error is not None:
                raise voice_error

    monkeypatch.setattr(main_mod, "build_runtime", make_runtime)
    monkeypatch.setattr(audio.stt, "MoonshineSTT", lambda _c: _CtxStub("stt", events))
    monkeypatch.setattr(
        audio.device, "AudioDevice", lambda _c: _CtxStub("device", events, healthy=device_healthy)
    )
    monkeypatch.setattr(audio.tts, "create_tts_engine", lambda *_a, **_k: _Passthrough())
    monkeypatch.setattr(audio.output, "AudioOutputArbitrator", _Passthrough)
    monkeypatch.setattr(audio.wake_word, "WakeWordDetector", _Passthrough)
    monkeypatch.setattr(transports.voice_io, "VoiceIO", _FakeVoiceIO)
    monkeypatch.setattr(transports.voice_support, "FillerPlayer", _Passthrough)
    monkeypatch.setattr(transports.voice_support, "SystemdNotifier", _Passthrough)
    monkeypatch.setattr(transports.voice, "VoiceTransport", _FakeVoiceTransport)
    _patch_web(monkeypatch, events, records, start_error=web_start_error)
    return events, records


def test_parse_args_web_no_web_and_session_id(capsys: pytest.CaptureFixture[str]) -> None:
    web_default = parse_args(["--web"])
    assert web_default.web_mode is True
    assert web_default.session_id is None

    web_custom = parse_args(
        ["--web", "--tone", "sassy", "--backend", "local", "--session-id", "custom_phone"]
    )
    assert web_custom.web_mode is True
    assert web_custom.text_mode is False
    assert web_custom.no_web is False
    assert web_custom.tone == "sassy"
    assert web_custom.backend == "local"
    assert web_custom.session_id == "custom_phone"

    voice_no_web = parse_args(["--no-web"])
    assert voice_no_web.no_web is True
    assert voice_no_web.session_id == "local"

    with pytest.raises(SystemExit):
        parse_args(["--web", "--session-id", "bad id!"])
    assert "session-id" in capsys.readouterr().err

    for bad in (
        ["--web", "--no-web"], ["--text", "--no-web"],
        ["--stats", "--no-web"], ["--monthly-email", "--no-web"],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad)
        assert "--no-web only applies to voice mode" in capsys.readouterr().err

    for bad_tone in (["--tone", "sassy"], ["--stats", "--tone", "sassy"]):
        with pytest.raises(SystemExit):
            parse_args(bad_tone)
        assert "--tone requires --text or --web" in capsys.readouterr().err

    for conflict in (["--web", "--text"], ["--web", "--stats"], ["--web", "--monthly-email"]):
        with pytest.raises(SystemExit):
            parse_args(conflict)


async def test_default_web_ui_dir_serves_all_pwa_assets(tmp_path: Path) -> None:
    cfg = _cfg_in_tmp(tmp_path)
    async with build_runtime(cfg, cfg_mod.load_prompts(), AddressesConfig({})) as rt:
        transport = WebTransport(
            cfg.web, rt.engine, rt.sessions, rt.timers,
            stats_fn=lambda: "ok", static_dir=DEFAULT_WEB_UI_DIR,
        )
        async with TestClient(TestServer(transport.build_app())) as client:
            for path, ctype, required in (
                ("/", "text/html", ("viewport-fit=cover", "apple-mobile-web-app-capable")),
                ("/app.js", "javascript", ('"use strict"', "tier4", "visualViewport")),
                ("/style.css", "text/css", ("100dvh", "safe-area-inset", "[hidden]")),
                ("/icon.svg", "image/svg+xml", ("<svg",)),
            ):
                resp = await client.get(path)
                assert resp.status == 200
                assert ctype in resp.headers["Content-Type"]
                assert resp.headers["X-Content-Type-Options"] == "nosniff"
                text = await resp.text()
                for token in required:
                    assert token in text
                if path == "/app.js":
                    assert "innerHTML" not in text

            manifest = await client.get("/manifest.json")
            assert manifest.status == 200
            assert manifest.headers["X-Content-Type-Options"] == "nosniff"
            parsed = json.loads(await manifest.text())
            assert parsed["display"] == "standalone"
            assert parsed["start_url"] == "/"


async def test_run_web_cli_lifecycle_reaper_start_failure_and_sigterm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    records: list[_WebRecord] = []
    handlers = _patch_signals(monkeypatch, events)
    now = 100.0
    timers = TimerManager(clock=lambda: now)
    timers.add("pasta", seconds=5)
    now = 106.0
    orig_build_runtime = build_runtime

    def runtime_with_expired(
        cfg: AppConfig, prompts: PromptsConfig, addresses: AddressesConfig, *,
        dev: bool = False, http_client: httpx.AsyncClient | None = None,
    ) -> RuntimeBundle:
        base = orig_build_runtime(cfg, prompts, addresses, dev=dev, http_client=http_client)
        base.timers = timers
        return base

    monkeypatch.setattr(main_mod, "build_runtime", runtime_with_expired)

    def stop_soon() -> None:
        asyncio.get_running_loop().call_later(0.02, handlers[signal.SIGTERM])

    _patch_web(monkeypatch, events, records, on_start=stop_soon)

    def fail_connect(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    out: list[str] = []
    cfg = _cfg_in_tmp(tmp_path / "normal")
    code = await run_web_cli(
        parse_args(
            ["--web", "--tone", "sassy", "--backend", "local", "--session-id", "custom_phone",
             "--dev"]
        ),
        cfg, cfg_mod.load_prompts(), load_model_costs(), output_fn=out.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(fail_connect)),
    )
    rendered = "".join(out)
    assert code == 0
    assert f"http://{cfg.web.host}:{cfg.web.port}" in rendered
    assert "not reachable yet" in rendered
    assert "[alarm] Timer finished: pasta\n" in rendered
    assert timers.list_active() == []
    assert events == [
        "sig.add:SIGINT", "sig.add:SIGTERM", "web.start", "web.close",
        "sig.remove:SIGINT", "sig.remove:SIGTERM",
    ]
    assert len(records) == 1
    assert records[0].cfg.session_id == "custom_phone"
    assert records[0].default_tone == "sassy"
    assert records[0].default_backend == "local"
    assert records[0].static_dir == DEFAULT_WEB_UI_DIR
    assert "Local Home Assistant Stats (dev)" in records[0].stats_fn()

    # Verify listening URL is not printed if start() raises OSError
    fail_out: list[str] = []
    _patch_web(monkeypatch, events, records, start_error=OSError("address in use"))
    with pytest.raises(OSError, match="address in use"):
        await run_web_cli(
            parse_args(["--web"]), _cfg_in_tmp(tmp_path / "bind_err"),
            cfg_mod.load_prompts(), load_model_costs(), output_fn=fail_out.append,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ok_llama)),
        )
    assert "Web UI listening" not in "".join(fail_out)

    # Verify SIGTERM during prefix warmup exits before WebTransport is constructed
    records.clear()
    never = asyncio.Event()

    async def stalled_tokenize(_req: httpx.Request) -> httpx.Response:
        handlers[signal.SIGTERM]()
        await never.wait()
        return httpx.Response(200)

    sig_out: list[str] = []
    sig_code = await run_web_cli(
        parse_args(["--web"]), _cfg_in_tmp(tmp_path / "early"),
        cfg_mod.load_prompts(), load_model_costs(), output_fn=sig_out.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(stalled_tokenize)),
    )
    assert sig_code == 0
    assert records == []
    assert sig_out == []

    # Verify --backend gemini still runs /tokenize but skips /v1/chat/completions KV prefill
    gem_paths: list[str] = []

    def track_llama(req: httpx.Request) -> httpx.Response:
        gem_paths.append(req.url.path)
        return _ok_llama(req)

    _patch_web(monkeypatch, events, records, on_start=stop_soon)
    gem_out: list[str] = []
    gem_code = await run_web_cli(
        parse_args(["--web", "--backend", "gemini"]),
        _cfg_in_tmp(tmp_path / "gemini_only"),
        cfg_mod.load_prompts(), load_model_costs(), output_fn=gem_out.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(track_llama)),
    )
    assert gem_code == 0
    assert "/tokenize" in gem_paths
    assert "/v1/chat/completions" not in gem_paths


def test_main_web_dispatch_and_keyboard_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[CliArgs] = []

    async def fake_run_web_cli(
        args: CliArgs, _cfg: AppConfig, _prompts: PromptsConfig,
        _costs: Mapping[str, ModelCost], *, output_fn: OutputFn | None = None,
        http_client: httpx.AsyncClient | None = None, static_dir: Path | None = None,
    ) -> int:
        del output_fn, http_client, static_dir
        calls.append(args)
        raise KeyboardInterrupt

    monkeypatch.setattr(main_mod, "run_web_cli", fake_run_web_cli)
    raw: object = yaml.safe_load(
        (Path(__file__).resolve().parent.parent / "config/settings.yaml").read_text("utf-8")
    )
    assert isinstance(raw, dict)
    assert isinstance(raw.get("telemetry"), dict)
    raw["telemetry"]["logs_dir"] = str(tmp_path / "logs")
    raw["telemetry"]["tmpfs_dir"] = str(tmp_path / "tmpfs")
    cfg_path = tmp_path / "settings.yaml"
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    out: list[str] = []
    assert main(["--config", str(cfg_path), "--web"], output_fn=out.append, dotenv_path=None) == 0
    assert len(calls) == 1
    assert calls[0].web_mode is True
    assert out == ["\n"]


async def test_run_voice_cli_web_cohosting_teardown_and_opt_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events, records = _stub_voice_and_web(monkeypatch, device_healthy=False)
    code = await run_voice_cli(
        parse_args(["--backend", "local", "--dev"]),
        _cfg_in_tmp(tmp_path / "cohost", web_enabled=True), cfg_mod.load_prompts(),
        output_fn=lambda _s: None,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ok_llama)),
    )
    assert code == 1
    assert len(records) == 1
    assert records[0].default_backend == "local"
    assert "Local Home Assistant Stats (dev)" in records[0].stats_fn()
    assert events == [
        "stt.enter", "device.enter", "web.start", "voice.run", "web.close",
        "device.exit", "stt.exit", "runtime.aclose",
    ]

    err_events, _ = _stub_voice_and_web(monkeypatch, voice_error=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        await run_voice_cli(
            parse_args([]), _cfg_in_tmp(tmp_path / "err", web_enabled=True),
            cfg_mod.load_prompts(), output_fn=lambda _s: None,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ok_llama)),
        )
    assert err_events == [
        "stt.enter", "device.enter", "web.start", "voice.run", "web.close",
        "device.exit", "stt.exit", "runtime.aclose",
    ]

    bind_events, _ = _stub_voice_and_web(monkeypatch, web_start_error=OSError("port busy"))
    _patch_signals(monkeypatch, bind_events)
    with pytest.raises(OSError, match="port busy"):
        await run_voice_cli(
            parse_args([]), _cfg_in_tmp(tmp_path / "bind_fail", web_enabled=True),
            cfg_mod.load_prompts(), output_fn=lambda _s: None,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ok_llama)),
        )
    assert bind_events == [
        "sig.add:SIGINT", "sig.add:SIGTERM", "stt.enter", "device.enter", "web.start",
        "device.exit", "stt.exit", "runtime.aclose", "sig.remove:SIGINT", "sig.remove:SIGTERM",
    ]

    for argv, enabled in ((["--no-web"], True), ([], False)):
        skip_events, skip_records = _stub_voice_and_web(monkeypatch)
        skip_code = await run_voice_cli(
            parse_args(argv), _cfg_in_tmp(tmp_path / f"skip_{enabled}", web_enabled=enabled),
            cfg_mod.load_prompts(), output_fn=lambda _s: None,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(_ok_llama)),
        )
        assert skip_code == 0
        assert skip_records == []
        assert "web.start" not in skip_events
