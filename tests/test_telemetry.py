from __future__ import annotations

import json
import logging
from pathlib import Path
from types import MappingProxyType

import pytest

from core.config import TelemetryConfig
from core.logging_config import LOGGER_NAME, configure_logging, format_routing_trace
from core.telemetry import (
    ErrorTelemetry,
    TelemetryWriter,
    ToolCallMetric,
    TurnTelemetry,
    read_pi_health,
)


def _make_telemetry_cfg(
    logs_dir: Path,
    tmpfs_dir: Path,
    *,
    flush_interval_seconds: float = 30.0,
) -> TelemetryConfig:
    return TelemetryConfig(
        logs_dir=str(logs_dir),
        tmpfs_dir=str(tmpfs_dir),
        flush_interval_seconds=flush_interval_seconds,
        email_from="bot@example.com",
        email_to="user@example.com",
    )


def _sample_turn(
    turn_id: str = "t1",
    *,
    cue_matched: str | None = None,
    tool_calls: tuple[ToolCallMetric, ...] = (),
) -> TurnTelemetry:
    return TurnTelemetry(
        timestamp="2026-12-24T10:15:00-05:00",
        turn_id=turn_id,
        session_id="local",
        source="voice",
        tone="neutral",
        route_taken="local_balanced",
        model_name="LFM3-1.7B",
        wake_word="hey_jarvis_v0.1",
        cue_matched=cue_matched,
        prompt_tokens=710,
        completion_tokens=28,
        thinking_tokens=0,
        tool_calls=tool_calls,
        stt_ms=140.0,
        ttft_ms=410.0,
        llm_ms=1250.0,
        tts_ttfa_ms=95.0,
        e2e_ms=1380.0,
        rss_mb=412.0,
        soc_temp_c=56.2,
        throttled_flags="0x0",
        user_preview="What is the weather?",
        assistant_preview="It is sunny and 5 degrees.",
    )


def test_turn_and_error_telemetry_round_trip_and_validation() -> None:
    tool = ToolCallMetric(name="get_weather", duration_ms=120.4, ok=True, mutating=False)
    turn = _sample_turn(cue_matched="think carefully", tool_calls=(tool,))
    restored = TurnTelemetry.from_dict(json.loads(json.dumps(turn.to_dict())))
    assert restored == turn

    cold_turn = TurnTelemetry(
        timestamp="2026-12-24T10:20:00-05:00",
        turn_id="t2",
        session_id="console",
        source="console",
        tone="sassy",
        route_taken="stop",
        model_name="none",
        soc_temp_c=-2.5,
    )
    assert TurnTelemetry.from_dict(cold_turn.to_dict()) == cold_turn

    backing = {"route": "gemini", "model": "gemini-helium"}
    err = ErrorTelemetry(
        timestamp="2026-12-24T10:21:00-05:00",
        turn_id="t2",
        session_id="console",
        error_type="TimeoutError",
        error_message="Gemini TTFT timed out",
        context=MappingProxyType(backing),
    )
    backing["model"] = "mutated"
    assert err.context["model"] == "gemini-helium"
    restored_err = ErrorTelemetry.from_dict(json.loads(json.dumps(err.to_dict())))
    assert restored_err == err

    with pytest.raises(ValueError, match="route_taken"):
        TurnTelemetry.from_dict({**cold_turn.to_dict(), "route_taken": "unknown_route"})
    with pytest.raises(TypeError, match="prompt_tokens"):
        TurnTelemetry.from_dict({**cold_turn.to_dict(), "prompt_tokens": True})
    with pytest.raises(ValueError, match="prompt_tokens"):
        TurnTelemetry.from_dict({**cold_turn.to_dict(), "prompt_tokens": -1})
    with pytest.raises(ValueError, match="duration_ms"):
        ToolCallMetric(name="calc", duration_ms=-0.1, ok=True)
    with pytest.raises(ValueError, match="ttft_ms"):
        TurnTelemetry.from_dict({**cold_turn.to_dict(), "ttft_ms": -5.0})
    with pytest.raises(ValueError, match="soc_temp_c"):
        TurnTelemetry.from_dict({**cold_turn.to_dict(), "soc_temp_c": float("nan")})


def test_read_pi_health_reads_files_hwmon_and_missing(tmp_path: Path) -> None:
    proc = tmp_path / "status"
    proc.write_text("Name:\tpython3\nVmRSS:\t  524288 kB\nThreads:\t2\n", encoding="utf-8")
    thermal = tmp_path / "temp"
    thermal.write_text("54320\n", encoding="utf-8")
    throttled = tmp_path / "get_throttled"
    throttled.write_text("0x50000\n", encoding="utf-8")

    health = read_pi_health(
        proc_status_path=proc,
        thermal_path=thermal,
        throttled_path=throttled,
    )
    assert health.rss_mb == 512.0
    assert health.soc_temp_c == 54.32
    assert health.throttled_flags == "0x50000"

    hwmon_root = tmp_path / "hwmon"
    (hwmon_root / "hwmon0").mkdir(parents=True)
    (hwmon_root / "hwmon0" / "name").write_text("cpu_thermal\n", encoding="utf-8")
    (hwmon_root / "hwmon3").mkdir(parents=True)
    (hwmon_root / "hwmon3" / "name").write_text("rpi_volt\n", encoding="utf-8")
    (hwmon_root / "hwmon3" / "in0_lcrit_alarm").write_text("1\n", encoding="utf-8")

    hwmon_health = read_pi_health(
        proc_status_path=proc,
        thermal_path=thermal,
        throttled_path=tmp_path / "missing_throttled",
        hwmon_root=hwmon_root,
    )
    assert hwmon_health.throttled_flags == "1"

    missing = read_pi_health(
        proc_status_path=tmp_path / "missing_status",
        thermal_path=tmp_path / "missing_temp",
        throttled_path=tmp_path / "missing_throttled",
        hwmon_root=None,
    )
    assert missing.rss_mb is None
    assert missing.soc_temp_c is None
    assert missing.throttled_flags is None


def test_telemetry_writer_buffers_flushes_and_recovers_staging(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    tmpfs_dir = tmp_path / "tmpfs"
    now = [100.0]
    cfg = _make_telemetry_cfg(logs_dir, tmpfs_dir, flush_interval_seconds=30.0)

    writer = TelemetryWriter(cfg, clock=lambda: now[0])
    writer.record_turn(_sample_turn("t1"))
    assert (tmpfs_dir / "turns.jsonl").exists()
    assert not writer.turns_log_path.exists()

    now[0] = 129.0
    writer.record_turn(_sample_turn("t2"))
    assert not writer.turns_log_path.exists()

    now[0] = 130.0
    writer.record_turn(_sample_turn("t3"))
    assert writer.turns_log_path.exists()
    assert not (tmpfs_dir / "turns.jsonl").exists()
    assert writer.flush() == 0

    # Leftover staging file must be drained ahead of new tmpfs records to preserve order
    staging = tmpfs_dir / "turns.jsonl.flushing"
    staging.write_text(json.dumps(_sample_turn("t3b").to_dict()) + "\n", encoding="utf-8")
    writer.record_turn(_sample_turn("t4"))
    writer.record_error(
        ErrorTelemetry(
            timestamp="2026-12-24T10:25:00-05:00",
            turn_id="t4",
            session_id="local",
            error_type="OSError",
            error_message="USB mic reset",
        )
    )
    assert writer.close() == 3

    turns = [
        TurnTelemetry.from_dict(json.loads(line))
        for line in writer.turns_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert [t.turn_id for t in turns] == ["t1", "t2", "t3", "t3b", "t4"]
    errors = [
        ErrorTelemetry.from_dict(json.loads(line))
        for line in writer.errors_log_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(errors) == 1
    assert errors[0].error_type == "OSError"


def test_telemetry_writer_dev_same_dir_and_error_resilience(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"
    tmpfs_dir = tmp_path / "tmpfs"
    cfg = _make_telemetry_cfg(logs_dir, tmpfs_dir, flush_interval_seconds=60.0)

    with TelemetryWriter(cfg, dev=True) as writer:
        assert writer.turns_log_path == logs_dir / "dev_turns.jsonl"
        assert writer.errors_log_path == logs_dir / "dev_errors.jsonl"
        writer.record_turn(_sample_turn("dev-1"))

    assert (logs_dir / "dev_turns.jsonl").exists()
    assert not (logs_dir / "turns.jsonl").exists()

    same_dir = tmp_path / "same"
    with TelemetryWriter(_make_telemetry_cfg(same_dir, same_dir)) as same_writer:
        same_writer.record_turn(_sample_turn("same-1"))
        assert same_writer.flush() == 0
    assert len((same_dir / "turns.jsonl").read_text(encoding="utf-8").splitlines()) == 1

    # A regular file path cannot be mkdir'd, simulating an unwritable tmpfs mount
    blocked_tmpfs = tmp_path / "not_a_dir"
    blocked_tmpfs.write_text("file", encoding="utf-8")
    fallback_logs = tmp_path / "fallback_logs"
    with TelemetryWriter(_make_telemetry_cfg(fallback_logs, blocked_tmpfs)) as fallback_writer:
        fallback_writer.record_turn(_sample_turn("fb-1"))
        assert fallback_writer.turns_log_path.exists()
        assert fallback_writer.flush() == 0

    # Unwritable logs_dir defers flush without raising and keeps .flushing intact for retry
    blocked_logs = tmp_path / "blocked_logs"
    blocked_logs.write_text("file", encoding="utf-8")
    retry_tmpfs = tmp_path / "retry_tmpfs"
    retry_writer = TelemetryWriter(_make_telemetry_cfg(blocked_logs, retry_tmpfs))
    retry_writer.record_turn(_sample_turn("retry-1"))
    assert retry_writer.flush() == 0
    assert (retry_tmpfs / "turns.jsonl.flushing").exists()

    blocked_logs.unlink()
    assert retry_writer.flush() == 1
    assert not (retry_tmpfs / "turns.jsonl.flushing").exists()
    recovered = json.loads((blocked_logs / "turns.jsonl").read_text(encoding="utf-8").strip())
    assert recovered["turn_id"] == "retry-1"


def test_configure_logging_and_format_routing_trace(tmp_path: Path) -> None:
    logger = configure_logging(logs_dir=tmp_path, debug=False, dev=False)
    try:
        assert logger.name == LOGGER_NAME
        assert logger.level == logging.INFO
        assert logger.propagate is False
        assert len(logger.handlers) == 2

        logger = configure_logging(logs_dir=tmp_path, debug=True, dev=True)
        assert logger.level == logging.DEBUG
        assert len(logger.handlers) == 2
        logger.debug("routing trace test")
        for handler in logger.handlers:
            handler.flush()
        log_file = tmp_path / "dev_application.log"
        assert log_file.exists()
        assert "routing trace test" in log_file.read_text(encoding="utf-8")
    finally:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

    rich_turn = _sample_turn(
        cue_matched="ask gemini",
        tool_calls=(
            ToolCallMetric(name="get_weather", duration_ms=120.2, ok=True),
            ToolCallMetric(name="web_search", duration_ms=450.8, ok=False),
        ),
    )
    trace = format_routing_trace(rich_turn)
    assert trace.startswith("[ROUTE] session=local tone=neutral route=local_balanced")
    assert "cue=ask gemini" in trace
    assert "tools=get_weather(120ms:ok),web_search(451ms:err)" in trace
    assert "tok=710/28(think=0)" in trace
    assert "ttft=410ms llm=1250ms" in trace
    assert "e2e=1380ms rss=412.0MB temp=56.2C throttled=0x0" in trace

    bare_turn = TurnTelemetry(
        timestamp="2026-12-24T10:30:00-05:00",
        turn_id="t5",
        session_id="discord\n1\t2",
        source="discord",
        tone="sassy",
        route_taken="local_quality",
        model_name="LFM3\r1.7B",
        cue_matched="think\ncarefully",
        tool_calls=(ToolCallMetric(name="get\tweather", duration_ms=50.0, ok=True),),
        thinking_enabled=True,
        prompt_tokens=100,
        completion_tokens=40,
        thinking_tokens=85,
        e2e_ms=920.0,
        throttled_flags="0x0\nFAKE",
    )
    bare_trace = format_routing_trace(bare_turn)
    assert "\n" not in bare_trace
    assert "\r" not in bare_trace
    assert "\t" not in bare_trace
    assert "session=discord 1 2" in bare_trace
    assert "cue=think carefully" in bare_trace
    assert "model=LFM3 1.7B" in bare_trace
    assert "tools=get weather(50ms:ok)" in bare_trace
    assert "throttled=0x0 FAKE" in bare_trace
    assert "ttft=" not in bare_trace
    assert "rss=" not in bare_trace
