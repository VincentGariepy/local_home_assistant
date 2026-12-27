from __future__ import annotations

import asyncio
import builtins
import json
import logging
import ssl
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from types import TracebackType
from typing import Self

import httpx
import pytest
import yaml

import main as main_mod
from core.config import (
    AddressesConfig,
    AppConfig,
    PromptsConfig,
    TelemetryConfig,
    load_config,
    load_prompts,
)
from core.reporting import GMAIL_PASSWORD_ENV, load_model_costs
from core.session import TurnRecord
from core.telemetry import LOGGER_NAME, TurnTelemetry
from main import CliArgs, RuntimeBundle, build_runtime, main, parse_args, run_console_cli
from tools.registry import JsonMap
from tools.timer_tool import TimerManager
from transports.console import ConsoleTransport, OutputFn, _StdinReader

_REPO_ROOT = Path(__file__).resolve().parent.parent
_EXPECTED_TOOLS = frozenset({
    "add_timer", "list_timers", "delete_timer", "get_route", "get_weather",
    "web_search", "calculate", "end_chat", "get_current_time",
})


def _cfg_in_tmp(tmp_path: Path) -> AppConfig:
    tel = TelemetryConfig(
        str(tmp_path / "logs"), str(tmp_path / "tmpfs"), 60.0,
        "bot@example.com", "owner@example.com",
    )
    return replace(load_config(), telemetry=tel)


def _write_settings_yaml(tmp_path: Path) -> Path:
    raw: object = yaml.safe_load((_REPO_ROOT / "config/settings.yaml").read_text(encoding="utf-8"))
    assert isinstance(raw, dict)
    tel = raw.get("telemetry")
    assert isinstance(tel, dict)
    tel["logs_dir"] = str(tmp_path / "logs")
    tel["tmpfs_dir"] = str(tmp_path / "tmpfs")
    tel["email_from"] = "bot@example.com"
    tel["email_to"] = "owner@example.com"
    out = tmp_path / "settings.yaml"
    out.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return out


def _make_runtime(
    tmp_path: Path,
    handler: Callable[[httpx.Request], httpx.Response],
    *,
    dev: bool = False,
) -> RuntimeBundle:
    cfg = _cfg_in_tmp(tmp_path)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return build_runtime(cfg, load_prompts(), AddressesConfig({}), dev=dev, http_client=client)


def _sse(events: Sequence[JsonMap | str]) -> bytes:
    return "".join(
        f"data: {ev if isinstance(ev, str) else json.dumps(ev)}\n\n" for ev in events
    ).encode("utf-8")


def _local_text(chunks: Sequence[str]) -> httpx.Response:
    usage: JsonMap = {"choices": [], "usage": {"prompt_tokens": 20, "completion_tokens": 6}}
    events: list[JsonMap | str] = [{"choices": [{"delta": {"content": c}}]} for c in chunks]
    return httpx.Response(200, content=_sse([*events, usage, "[DONE]"]))


def _local_end_chat(reply: str) -> httpx.Response:
    tc: JsonMap = {"index": 0, "id": "c1", "function": {"name": "end_chat", "arguments": "{}"}}
    usage: JsonMap = {"choices": [], "usage": {"prompt_tokens": 25, "completion_tokens": 5}}
    delta: JsonMap = {"content": reply, "tool_calls": [tc]}
    return httpx.Response(200, content=_sse([{"choices": [{"delta": delta}]}, usage, "[DONE]"]))


def _turn(turn_id: str, timestamp: str, *, route: str = "local_balanced") -> TurnTelemetry:
    is_gem = route == "gemini"
    return TurnTelemetry(
        timestamp, turn_id, "local", "console", "neutral",
        "gemini" if is_gem else "local_balanced",
        "gemini-helium" if is_gem else "LFM3-1.7B",
        prompt_tokens=100, completion_tokens=20, ttft_ms=120.0, llm_ms=300.0, e2e_ms=350.0,
    )


async def test_stdin_reader_lines_eof_and_os_error(monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str | Exception] = ["hello", EOFError(), OSError("EIO")]

    def fake_input(_prompt: str = "") -> str:
        item = events.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(builtins, "input", fake_input)
    reader = _StdinReader()
    assert await reader.readline("p> ") == "hello"
    assert await reader.readline("p> ") is None
    with pytest.raises(OSError, match="EIO"):
        await reader.readline("p> ")


class _FakeSMTP:
    def __init__(self, sent: list[str]) -> None:
        self._sent = sent

    def ehlo(self) -> None:
        pass

    def starttls(self, *, context: ssl.SSLContext | None = None) -> None:
        pass

    def login(self, user: str, password: str) -> None:
        pass

    def sendmail(self, from_addr: str, to_addrs: str | Sequence[str], msg: str) -> None:
        self._sent.append(msg)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, _t: type[BaseException] | None, _v: BaseException | None, _tb: TracebackType | None
    ) -> None:
        pass


async def test_console_slash_commands_and_eof(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, lambda _req: _local_text(["ok"]), dev=True)
    rt.sessions.record_turn("local", TurnRecord("hi", "hello", "neutral", "local"))

    with pytest.raises(ValueError, match="alarm_poll_interval_s"):
        ConsoleTransport(rt.engine, rt.sessions, rt.timers, alarm_poll_interval_s=True)

    script = iter([
        "  ", "/HELP", "/help extra", "/tone", "/tone sassy", "/tone bad",
        "/backend", "/backend local", "/backend bad", "/reset other", "/reset",
        "/stats foo", "/stats", "/quit now", "/exit now", "/bogus", "/quit",
    ])
    prompts_seen: list[str] = []
    chunks: list[str] = []
    eof_chunks: list[str] = []

    async def fake_input(prompt: str) -> str | None:
        prompts_seen.append(prompt)
        return next(script, None)

    async def eof_input(_prompt: str) -> str | None:
        return None

    async with rt:
        await ConsoleTransport(
            rt.engine,
            rt.sessions,
            rt.timers,
            stats_fn=lambda: "Stats Report\n",
            input_fn=fake_input,
            output_fn=chunks.append,
            alarm_poll_interval_s=0.05,
        ).run()
        await ConsoleTransport(
            rt.engine,
            rt.sessions,
            rt.timers,
            input_fn=eof_input,
            output_fn=eof_chunks.append,
        ).run()

    text = "".join(chunks)
    for expected in (
        "/tone [neutral|sassy]", "Usage: /help", "Current tone: neutral", "Tone set to sassy.",
        "Usage: /tone [neutral|sassy]", "Current backend: hybrid", "Backend set to local.",
        "Usage: /backend [hybrid|local|gemini]", "Usage: /reset", "Session reset.",
        "Usage: /stats", "Stats Report\n", "Usage: /quit", "Usage: /exit",
        "Unknown command. Type /help for options.",
    ):
        assert expected in text
    assert rt.sessions.get_turns("local") == ()
    assert any("[sassy|local] you> " in p for p in prompts_seen)
    assert "Local Home Assistant (console mode)" in "".join(eof_chunks)


async def test_console_streaming_filler_stop_end_chat_and_alarm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for env_key in ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_AI_KEY"):
        monkeypatch.delenv(env_key, raising=False)
    responses = iter([
        _local_text(["Hello ", "there!"]),
        _local_text(["Deep answer."]),
        _local_text(["Local fallback."]),
        _local_end_chat("Goodbye."),
        _local_text(["Fresh!"]),
    ])
    rt = _make_runtime(
        tmp_path,
        lambda req: httpx.Response(404) if req.url.path == "/tokenize" else next(responses),
    )
    now = 100.0
    timers = TimerManager(clock=lambda: now)
    timers.add("pasta", seconds=5)
    now = 106.0

    script = iter([
        "hello", "think carefully about pi", "ask gemini 2+2",
        "thanks, bye", "new chat", "stop", "/exit",
    ])
    chunks: list[str] = []

    async def fake_input(_prompt: str) -> str | None:
        await asyncio.sleep(0.02)
        return next(script, None)

    async with rt:
        await ConsoleTransport(
            rt.engine,
            rt.sessions,
            timers,
            input_fn=fake_input,
            output_fn=chunks.append,
            alarm_poll_interval_s=0.01,
        ).run()

    text = "".join(chunks)
    for expected in (
        "assistant> Hello there!\n", "[filler:tier3]", "[notice] Gemini is unreachable",
        "assistant> Local fallback.\n", "[ROUTE]", "assistant> Goodbye.\n",
        "[session closed — next message starts fresh]\n", "assistant> Fresh!\n",
        "[stopped — session closed]\n", "[ALARM] Timer 'pasta' finished!",
    ):
        assert expected in text


async def test_build_runtime_and_console_cli_empty_stats_and_warning(tmp_path: Path) -> None:
    rt = _make_runtime(tmp_path, lambda _req: httpx.Response(503), dev=True)
    async with rt:
        assert rt.registry.names() == _EXPECTED_TOOLS
        rt.telemetry.record_turn(_turn("t99", "2026-12-24T12:00:00+00:00"))
        assert not rt.telemetry.turns_log_path.exists()
    assert rt.telemetry.turns_log_path.exists()
    assert "t99" in rt.telemetry.turns_log_path.read_text(encoding="utf-8")

    chunks: list[str] = []
    script = iter(["/stats", "/quit"])

    def fail_connect(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    async def fake_input(_prompt: str) -> str | None:
        return next(script, None)

    code = await run_console_cli(
        parse_args(["--text", "--dev"]),
        _cfg_in_tmp(tmp_path / "empty"),
        load_prompts(),
        load_model_costs(),
        input_fn=fake_input,
        output_fn=chunks.append,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(fail_connect)),
    )
    out = "".join(chunks)
    assert code == 0
    assert "not reachable yet" in out
    assert "Local Home Assistant Stats (dev)" in out
    assert "Turns: 0" in out


def test_parse_args_valid_and_errors() -> None:
    parsed = parse_args(
        ["--no_audio", "--backend", "local", "--tone", "sassy", "--session-id", "s2"]
    )
    assert parsed.text_mode is True
    assert parsed.backend == "local"
    assert parsed.tone == "sassy"
    assert parsed.session_id == "s2"

    invalid_cases = (
        ["--email"], ["--from-date", "2026-12-01"], ["--text", "--stats"],
        ["--monthly-email", "--dev"], ["--stats", "--from-date", "not-a-date"],
        ["--stats", "--from-date", "2026-12-31", "--to-date", "2026-12-01"],
    )
    for bad_argv in invalid_cases:
        with pytest.raises(SystemExit):
            parse_args(bad_argv)


def test_cli_stats_date_filter_and_email(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_path = _write_settings_yaml(tmp_path)
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    dev_lines = (
        json.dumps(_turn("d1", "2026-11-15T10:00:00+00:00").to_dict()) + "\n"
        + json.dumps(_turn("d2", "2026-12-20T10:00:00+00:00", route="gemini").to_dict()) + "\n"
    )
    (logs_dir / "dev_turns.jsonl").write_text(dev_lines, encoding="utf-8")

    stats_argv = [
        "--config", str(settings_path), "--stats", "--dev", "--email",
        "--from-date", "2026-12-01T00:00:00+00:00", "--to-date", "2026-12-31T23:59:59+00:00",
    ]
    monkeypatch.delenv(GMAIL_PASSWORD_ENV, raising=False)
    with pytest.raises(ValueError, match=GMAIL_PASSWORD_ENV):
        main(stats_argv, output_fn=lambda _s: None, dotenv_path=None)

    monkeypatch.setenv(GMAIL_PASSWORD_ENV, "test-app-password")
    sent: list[str] = []
    out: list[str] = []
    code = main(
        stats_argv,
        output_fn=out.append,
        smtp_factory=lambda _h, _p, _t: _FakeSMTP(sent),
        dotenv_path=None,
    )
    assert code == 0
    assert "Turns: 1 (Local: 0 [0.0%], Cloud: 1 [100.0%])" in "".join(out)
    assert len(sent) == 1
    assert "assistant_dev_stats_report.txt" in sent[0]


def test_cli_monthly_email_and_voice_dispatch_teardown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings_path = _write_settings_yaml(tmp_path)
    monthly_argv = ["--config", str(settings_path), "--monthly-email"]
    monkeypatch.delenv(GMAIL_PASSWORD_ENV, raising=False)
    with pytest.raises(ValueError, match=GMAIL_PASSWORD_ENV):
        main(monthly_argv, output_fn=lambda _s: None, dotenv_path=None)
    assert not (tmp_path / "logs" / "monthly_sent.txt").exists()

    monkeypatch.setenv(GMAIL_PASSWORD_ENV, "test-app-password")
    sent: list[str] = []
    monthly_out: list[str] = []

    def run_monthly() -> int:
        return main(
            monthly_argv,
            output_fn=monthly_out.append,
            smtp_factory=lambda _h, _p, _t: _FakeSMTP(sent),
            dotenv_path=None,
        )

    assert run_monthly() == 0
    assert run_monthly() == 0
    assert "Monthly report sent." in monthly_out[0]
    assert "already sent" in monthly_out[1]
    assert len(sent) == 1

    voice_calls: list[tuple[CliArgs, AppConfig, PromptsConfig]] = []

    async def fake_run_voice_cli(
        args: CliArgs,
        cfg: AppConfig,
        prompts: PromptsConfig,
        *,
        output_fn: OutputFn | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> int:
        assert http_client is None
        voice_calls.append((args, cfg, prompts))
        if output_fn is not None:
            output_fn("voice-started\n")
        return 0

    monkeypatch.setattr(main_mod, "run_voice_cli", fake_run_voice_cli)
    voice_out: list[str] = []
    assert main(["--config", str(settings_path)], output_fn=voice_out.append, dotenv_path=None) == 0
    assert len(voice_calls) == 1
    assert voice_calls[0][0].text_mode is False
    assert Path(voice_calls[0][1].audio.fillers_dir).is_absolute()
    assert voice_out == ["voice-started\n"]
    assert logging.getLogger(LOGGER_NAME).handlers == []
