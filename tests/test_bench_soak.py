from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from benchmarks import bench_soak
from core.config import Tone
from core.engine import BackendMode, TurnOutput
from core.llm_client import OnTokenCallback
from core.telemetry import PiHealth, TurnSource, TurnTelemetry


class _FakeTTS:
    sample_rate: int = 24000

    def __init__(self) -> None:
        self.calls: list[tuple[str, Tone]] = []

    def synthesize(
        self,
        text: str,
        tone: Tone,
        on_chunk: Callable[[NDArray[np.float32]], None] | None = None,
    ) -> NDArray[np.float32]:
        self.calls.append((text, tone))
        pcm = np.full(480, 0.1, dtype=np.float32)
        if on_chunk is not None:
            on_chunk(pcm)
        return pcm

    def warmup(self, text: str = "Ready.") -> None:
        _ = text


class _FakeEngine:
    def __init__(
        self,
        *,
        fail_turn: int | None = None,
        reply_override: str | None = None,
        stream_delay_s: float = 0.0,
    ) -> None:
        self._fail_turn = fail_turn
        self._reply_override = reply_override
        self._stream_delay_s = stream_delay_s
        self._turn = 0

    async def handle_text(
        self,
        text: str,
        *,
        session_id: str = "local",
        tone: Tone = "neutral",
        source: TurnSource = "console",
        backend_override: BackendMode = "hybrid",
        on_token: OnTokenCallback | None = None,
        tts_ttfa_fn: Callable[[], float | None] | None = None,
    ) -> TurnOutput:
        _ = (text, backend_override, tts_ttfa_fn)
        self._turn += 1
        failed = self._fail_turn == self._turn
        reply = self._reply_override or ("Unavailable." if failed else f"Reply {self._turn}.")
        if on_token is not None and not failed:
            on_token(reply[:5])
            if self._stream_delay_s > 0.0:
                await asyncio.sleep(self._stream_delay_s)
            on_token(reply[5:])
        telem = TurnTelemetry(
            timestamp="2026-01-01T12:00:00+00:00",
            turn_id=f"t{self._turn}",
            session_id=session_id,
            source=source,
            tone=tone,
            route_taken="local_balanced",
            model_name="LFM3-1.7B",
            completion_tokens=0 if failed else 5,
            ttft_ms=None if failed else 42.0,
            llm_ms=0.0 if failed else 120.0,
        )
        return TurnOutput(text=reply, ended_chat=False, stopped=False, telemetry=telem)


def test_parse_args_defaults_and_validation() -> None:
    args = bench_soak.parse_args([])
    assert args.turns == 10
    assert args.backend == "local"
    assert args.dev is True
    assert args.skip_voice_models is False
    assert args.llama_pid is None

    no_dev = bench_soak.parse_args(["--turns", "3", "--no-dev", "--skip-voice-models"])
    assert no_dev.turns == 3
    assert no_dev.dev is False
    assert no_dev.skip_voice_models is True

    with pytest.raises(SystemExit):
        bench_soak.parse_args(["--turns", "0"])
    with pytest.raises(SystemExit):
        bench_soak.parse_args(["--llama-pid", "0"])


def test_proc_and_throttle_helpers(tmp_path: Path) -> None:
    (tmp_path / "101").mkdir()
    (tmp_path / "101" / "comm").write_text("python3\n", encoding="utf-8")
    (tmp_path / "101" / "cmdline").write_bytes(b"/usr/bin/python3\x00main.py\x00")
    (tmp_path / "202").mkdir()
    (tmp_path / "202" / "comm").write_text("llama-server\n", encoding="utf-8")
    assert bench_soak.find_llama_server_pid(tmp_path) == 202

    (tmp_path / "202" / "comm").write_text("other\n", encoding="utf-8")
    (tmp_path / "202" / "cmdline").write_bytes(b"/opt/bin/llama-server\x00-m\x00x.gguf\x00")
    assert bench_soak.find_llama_server_pid(tmp_path) == 202
    assert bench_soak.find_llama_server_pid(tmp_path / "missing") is None

    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:        4096000 kB\nMemAvailable:    1536000 kB\n", encoding="utf-8"
    )
    assert bench_soak.read_mem_available_mb(meminfo) == 1500.0
    assert bench_soak.read_mem_available_mb(tmp_path / "missing") is None

    assert not bench_soak.is_throttle_alarm(None)
    assert not bench_soak.is_throttle_alarm("0")
    assert not bench_soak.is_throttle_alarm("0x0")
    assert not bench_soak.is_throttle_alarm("0000")
    assert not bench_soak.is_throttle_alarm("throttled=0x0")
    assert bench_soak.is_throttle_alarm("1")
    assert bench_soak.is_throttle_alarm("0x50000")
    assert bench_soak.is_throttle_alarm("throttled=0x50000")
    assert bench_soak.is_throttle_alarm("unexpected")


async def test_run_soak_tts_timing_rss_reuse_and_failure_modes() -> None:
    def _ok_health() -> PiHealth:
        return PiHealth(rss_mb=210.0, soc_temp_c=52.5, throttled_flags="throttled=0x0")

    def _alarm_health() -> PiHealth:
        return PiHealth(rss_mb=210.0, soc_temp_c=60.0, throttled_flags="1")

    tts = _FakeTTS()
    results, passed = await bench_soak.run_soak(
        _FakeEngine(stream_delay_s=0.05),
        turns=2,
        backend="local",
        tts=tts,
        max_clause_chars=150,
        llama_pid=None,
        prompts=(("neutral", "Hello"), ("sassy", "Pizza?")),
        health_fn=_ok_health,
    )
    assert passed is True
    assert len(results) == 2
    assert results[0].py_rss_mb == 210.0
    assert results[0].tts_ms is not None and results[0].tts_ms < 40.0
    assert results[0].total_ms >= 45.0
    assert [tone for _, tone in tts.calls] == ["neutral", "sassy"]

    # Dead/unreadable llama_pid maps to None (never 0.0) and marks the turn failed.
    dead_res, dead_passed = await bench_soak.run_soak(
        _FakeEngine(),
        turns=1,
        backend="local",
        tts=None,
        max_clause_chars=150,
        llama_pid=999_999_999,
        health_fn=_ok_health,
    )
    assert dead_passed is False
    assert dead_res[0].llama_rss_mb is None
    assert dead_res[0].llama_anon_mb is None
    assert dead_res[0].ok is False

    # Watchdog / fallback notices fail even when completion_tokens > 0.
    wd_res, wd_passed = await bench_soak.run_soak(
        _FakeEngine(reply_override="I ran out of time thinking about that. Please ask again."),
        turns=1,
        backend="local",
        tts=None,
        max_clause_chars=150,
        llama_pid=None,
        health_fn=_ok_health,
    )
    assert wd_passed is False
    assert wd_res[0].ok is False

    # Telemetry error-count delta marks the turn failed.
    err_calls = 0

    def _bump_errors() -> int:
        nonlocal err_calls
        err_calls += 1
        return err_calls

    err_res, err_passed = await bench_soak.run_soak(
        _FakeEngine(),
        turns=1,
        backend="local",
        tts=None,
        max_clause_chars=150,
        llama_pid=None,
        health_fn=_ok_health,
        error_count_fn=_bump_errors,
    )
    assert err_passed is False
    assert err_res[0].ok is False

    _, throttled = await bench_soak.run_soak(
        _FakeEngine(),
        turns=1,
        backend="local",
        tts=None,
        max_clause_chars=150,
        llama_pid=None,
        health_fn=_alarm_health,
    )
    assert throttled is False


def test_deploy_units_have_required_directives() -> None:
    root = Path(__file__).resolve().parent.parent / "deploy"
    assert "vm.swappiness=100" in (root / "99-local-assistant.conf").read_text(encoding="utf-8")

    llama = (root / "llama-server.service").read_text(encoding="utf-8")
    assert "OOMScoreAdjust=-500" in llama
    assert "http://127.0.0.1:8080/health" in llama
    assert "--reasoning-format auto" in llama
    assert 'kill -0 "$$MAINPID"' in llama
    assert "$$(seq 1 110)" in llama

    assistant = (root / "assistant.service").read_text(encoding="utf-8")
    assert "Type=notify" in assistant
    assert "WatchdogSec=30" in assistant
    assert "SupplementaryGroups=audio" in assistant
    assert "Environment=HF_HUB_OFFLINE=1" in assistant

    report_svc = (root / "monthly-report.service").read_text(encoding="utf-8")
    assert "Type=oneshot" in report_svc
    assert "main.py --monthly-email" in report_svc
    assert "Wants=network-online.target" in report_svc
    assert "After=network-online.target" in report_svc
    assert "StartLimitIntervalSec=30m" in report_svc
    assert "StartLimitBurst=4" in report_svc
    assert "Restart=on-failure" in report_svc
    assert "RestartSec=5m" in report_svc

    report_tmr = (root / "monthly-report.timer").read_text(encoding="utf-8")
    assert "OnCalendar=*-*-01 08:00:00" in report_tmr
    assert "Persistent=true" in report_tmr
