from __future__ import annotations

import json
import smtplib
import ssl
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Self

import pytest

from core.config import TelemetryConfig
from core.reporting import (
    GMAIL_PASSWORD_ENV,
    SMTP_HOST,
    SMTP_PORT,
    ModelCost,
    compute_stats,
    filter_by_date,
    format_stats_report,
    load_jsonl_errors,
    load_jsonl_turns,
    load_model_costs,
    previous_month_range,
    send_email_report,
    send_monthly_report_if_due,
)
from core.telemetry import ErrorTelemetry, RouteTaken, ToolCallMetric, TurnTelemetry


def _make_cfg(logs_dir: Path, tmpfs_dir: Path | None = None) -> TelemetryConfig:
    return TelemetryConfig(
        logs_dir=str(logs_dir),
        tmpfs_dir=str(logs_dir / "tmpfs" if tmpfs_dir is None else tmpfs_dir),
        flush_interval_seconds=30.0,
        email_from="bot@example.com",
        email_to="owner@example.com",
    )


def _turn(
    turn_id: str,
    timestamp: str,
    *,
    route: RouteTaken = "local_balanced",
    model: str = "LFM3-1.7B",
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    thinking_tokens: int = 0,
    tool_calls: tuple[ToolCallMetric, ...] = (),
    ttft_ms: float | None = 200.0,
    llm_ms: float | None = 500.0,
    e2e_ms: float = 650.0,
    rss_mb: float | None = 400.0,
    soc_temp_c: float | None = 52.0,
    throttled_flags: str | None = "0x0",
) -> TurnTelemetry:
    return TurnTelemetry(
        timestamp=timestamp,
        turn_id=turn_id,
        session_id="local",
        source="voice",
        tone="neutral",
        route_taken=route,
        model_name=model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        thinking_tokens=thinking_tokens,
        tool_calls=tool_calls,
        ttft_ms=ttft_ms,
        llm_ms=llm_ms,
        e2e_ms=e2e_ms,
        rss_mb=rss_mb,
        soc_temp_c=soc_temp_c,
        throttled_flags=throttled_flags,
    )


class FakeSMTPClient:
    def __init__(
        self,
        host: str,
        port: int,
        timeout: float,
        *,
        fail_on_send: Exception | None = None,
    ) -> None:
        self.host, self.port, self.timeout = host, port, timeout
        self.fail_on_send = fail_on_send
        self.calls: list[str] = []
        self.tls_context: ssl.SSLContext | None = None
        self.sent_messages: list[tuple[str, list[str], str]] = []

    def ehlo(self) -> None:
        self.calls.append("ehlo")

    def starttls(self, *, context: ssl.SSLContext | None = None) -> None:
        self.calls.append("starttls")
        self.tls_context = context

    def login(self, user: str, password: str) -> None:
        self.calls.append("login")

    def sendmail(self, from_addr: str, to_addrs: str | Sequence[str], msg: str) -> None:
        self.calls.append("sendmail")
        if self.fail_on_send is not None:
            raise self.fail_on_send
        recipients = [to_addrs] if isinstance(to_addrs, str) else list(to_addrs)
        self.sent_messages.append((from_addr, recipients, msg))

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.calls.append("exit")


def test_load_model_costs_and_validation(tmp_path: Path) -> None:
    costs = load_model_costs()
    assert len(costs) == 8
    assert costs["LFM3-1.7B"] == ModelCost(input_per_million=0.0, output_per_million=0.0)
    assert costs["gemini-helium"] == ModelCost(input_per_million=1.5, output_per_million=7.5)

    bad_neg = tmp_path / "neg.yaml"
    bad_neg.write_text("bad-model:\n  input: -0.5\n  output: 1.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad-model\.input"):
        load_model_costs(bad_neg)

    bad_bool = tmp_path / "bool.yaml"
    bad_bool.write_text("bad-model:\n  input: true\n  output: 1.0\n", encoding="utf-8")
    with pytest.raises(TypeError, match=r"bad-model\.input"):
        load_model_costs(bad_bool)

    with pytest.raises(TypeError, match="output_per_million"):
        ModelCost(input_per_million=0.0, output_per_million=True)


def test_load_jsonl_handles_missing_corrupted_and_tmpfs_merge(tmp_path: Path) -> None:
    assert load_jsonl_turns(tmp_path / "missing.jsonl") == []
    assert load_jsonl_errors(tmp_path / "missing_err.jsonl") == []

    logs_dir = tmp_path / "logs"
    tmpfs_dir = tmp_path / "tmpfs"
    logs_dir.mkdir()
    tmpfs_dir.mkdir()

    t1 = _turn("t1", "2026-11-10T09:00:00-05:00")
    t2 = _turn("t2", "2026-11-10T09:01:00-05:00")
    t3 = _turn("t3", "2026-11-10T09:02:00-05:00")

    (logs_dir / "turns.jsonl").write_bytes(
        (json.dumps(t1.to_dict()) + "\n\n").encode("utf-8")
        + b'{"turn_id":"t_torn","user_preview":"Qu\xc3'
    )
    # Duplicate t1 in .flushing simulates a crash between write and unlink
    (tmpfs_dir / "turns.jsonl.flushing").write_text(
        f"{json.dumps(t1.to_dict())}\n{json.dumps(t2.to_dict())}\n",
        encoding="utf-8",
    )
    (tmpfs_dir / "turns.jsonl").write_text(f"{json.dumps(t3.to_dict())}\n", encoding="utf-8")

    merged_turns = load_jsonl_turns(logs_dir / "turns.jsonl", tmpfs_dir=tmpfs_dir)
    assert [t.turn_id for t in merged_turns] == ["t1", "t2", "t3"]

    good_err = ErrorTelemetry("2026-11-10T09:05:00-05:00", "t1", "local", "RuntimeError", "boom")
    (logs_dir / "errors.jsonl").write_text(
        f"{json.dumps(good_err.to_dict())}\nnot-json\n", encoding="utf-8"
    )
    assert load_jsonl_errors(logs_dir / "errors.jsonl", tmpfs_dir=tmpfs_dir) == [good_err]


def test_filter_by_date_bounds_dst_and_validation() -> None:
    utc_dt = datetime(2026, 11, 15, 18, 0, tzinfo=UTC)
    local_equiv = utc_dt.astimezone().replace(tzinfo=None).isoformat(timespec="seconds")

    items = [
        ("before", "2026-10-31T23:59:59"),
        ("at_start", "2026-11-01T00:00:00"),
        ("utc_mid", utc_dt.isoformat()),
        ("naive_mid", local_equiv),
        ("at_end", "2026-12-01T00:00:00"),
    ]
    kept = filter_by_date(
        items,
        get_timestamp=lambda row: row[1],
        from_date="2026-11-01",
        to_date="2026-12-01",
    )
    assert [row[0] for row in kept] == ["at_start", "utc_mid", "naive_mid"]

    # DST fall-back: 01:30-04:00 (05:30Z) occurs before 01:20-05:00 (06:20Z)
    dst_items = [
        ("edt", "2026-11-01T01:30:00-04:00"),
        ("est", "2026-11-01T01:20:00-05:00"),
    ]
    dst_kept = filter_by_date(
        dst_items,
        get_timestamp=lambda row: row[1],
        from_date="2026-11-01T01:00:00-05:00",
        to_date="2026-11-01T02:00:00-05:00",
    )
    assert [row[0] for row in dst_kept] == ["est"]

    with pytest.raises(ValueError):
        filter_by_date([], get_timestamp=str, from_date="not-a-date")
    with pytest.raises(ValueError, match="from_date must be <= to_date"):
        filter_by_date([], get_timestamp=str, from_date="2026-12-01", to_date="2026-11-01")


def test_compute_stats_and_format_report() -> None:
    costs = load_model_costs()
    turns = [
        _turn(
            "t1",
            "2026-11-02T10:00:00",
            prompt_tokens=1000,
            completion_tokens=100,
            tool_calls=(ToolCallMetric(name="get_weather", duration_ms=100.0, ok=True),),
            ttft_ms=100.0,
            llm_ms=400.0,
            e2e_ms=500.0,
            rss_mb=380.0,
            soc_temp_c=50.5,
            throttled_flags="throttled=0x0",
        ),
        _turn(
            "t2",
            "2026-11-03T10:00:00",
            route="local_quality",
            prompt_tokens=2000,
            completion_tokens=200,
            thinking_tokens=300,
            tool_calls=(ToolCallMetric(name="get_weather", duration_ms=200.0, ok=False),),
            llm_ms=800.0,
            e2e_ms=1000.0,
            rss_mb=460.5,
            soc_temp_c=61.2,
            throttled_flags="0x00000",
        ),
        _turn(
            "t3",
            "2026-11-04T10:00:00",
            route="gemini",
            model="gemini-helium",
            prompt_tokens=1_000_000,
            completion_tokens=500_000,
            thinking_tokens=500_000,
            ttft_ms=600.0,
            llm_ms=1500.0,
            e2e_ms=1700.0,
            rss_mb=420.0,
            soc_temp_c=58.0,
            throttled_flags="throttled=0x50000",
        ),
        _turn(
            "t4",
            "2026-11-05T10:00:00",
            route="stop",
            model="none",
            prompt_tokens=0,
            completion_tokens=0,
            ttft_ms=None,
            llm_ms=None,
            e2e_ms=900.0,
            rss_mb=None,
            soc_temp_c=None,
            throttled_flags=None,
        ),
    ]
    errors = [
        ErrorTelemetry("2026-11-04T10:01:00", "t3", "local", "TimeoutError", "Gemini slow"),
        ErrorTelemetry("2026-11-05T10:01:00", "t4", "local", "TimeoutError", "Fallback hit"),
        ErrorTelemetry("2026-11-05T10:02:00", None, None, "OSError", "Mic unplugged"),
    ]

    report = compute_stats(turns, errors, costs)
    assert report.total_turns == 4
    assert report.local_turns == 3
    assert report.cloud_turns == 1
    assert report.local_pct == pytest.approx(75.0)
    assert report.cloud_pct == pytest.approx(25.0)

    by_model = {m.model_name: m for m in report.model_usage}
    assert "none" not in by_model
    assert by_model["LFM3-1.7B"].estimated_cost_usd == pytest.approx(0.0)
    # 1M input @ $1.50 + (0.5M completion + 0.5M thinking) @ $7.50 = $9.00
    assert by_model["gemini-helium"].estimated_cost_usd == pytest.approx(9.0)
    assert report.total_cost_usd == pytest.approx(9.0)

    assert len(report.tool_usage) == 1
    assert report.tool_usage[0].calls == 2
    assert report.tool_usage[0].errors == 1
    assert report.tool_usage[0].mean_duration_ms == pytest.approx(150.0)

    assert report.ttft_ms.count == 3
    assert report.ttft_ms.p50_ms == 200.0
    assert report.ttft_ms.p95_ms == 600.0
    assert report.e2e_ms.p50_ms == 900.0
    assert report.e2e_ms.p95_ms == 1700.0

    assert report.peak_rss_mb == 460.5
    assert report.peak_soc_temp_c == 61.2
    assert report.throttled_turns == 1
    assert report.error_counts["TimeoutError"] == 2
    assert report.error_counts["OSError"] == 1

    text = format_stats_report(report, title="November Stats")
    assert "Turns: 4 (Local: 3 [75.0%], Cloud: 1 [25.0%])" in text
    assert "Total Estimated Cost: $9.0000" in text
    assert "[unpriced]" not in text
    assert "Throttled Turns: 1" in text

    unpriced = compute_stats([_turn("u1", "2026-11-06T10:00:00", model="custom-llm")], [], costs)
    assert unpriced.model_usage[0].known_pricing is False
    assert "[unpriced]" in format_stats_report(unpriced, title="Unpriced")


def test_previous_month_range_and_monthly_email_delivery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert previous_month_range(datetime(2026, 7, 15)) == ("2026-06", "2026-06-01", "2026-07-01")
    assert previous_month_range(datetime(2026, 1, 2)) == ("2025-12", "2025-12-01", "2026-01-01")
    utc_now = datetime(2026, 1, 1, 1, 0, tzinfo=UTC)
    assert previous_month_range(utc_now) == previous_month_range(
        utc_now.astimezone().replace(tzinfo=None)
    )

    logs_dir = tmp_path / "logs"
    tmpfs_dir = tmp_path / "tmpfs"
    logs_dir.mkdir()
    tmpfs_dir.mkdir()
    cfg = _make_cfg(logs_dir, tmpfs_dir)

    monkeypatch.delenv(GMAIL_PASSWORD_ENV, raising=False)
    with pytest.raises(ValueError, match=GMAIL_PASSWORD_ENV):
        send_email_report(cfg, subject="Test", body="Hi")
    with pytest.raises(ValueError, match="CR or LF"):
        send_email_report(cfg, subject="Bad\r\nBcc: x@y.com", body="Hi", smtp_password="pw")
    with pytest.raises(ValueError, match="plain filename"):
        send_email_report(
            cfg,
            subject="Test",
            body="Hi",
            attachment_name="../a.txt",
            smtp_password="pw",
        )

    dec_turn = _turn("dec-1", "2025-12-20T12:00:00", route="gemini", model="gemini-helium")
    unflushed_dec = _turn("dec-2", "2025-12-31T23:55:00")
    jan_turn = _turn("jan-1", "2026-01-02T12:00:00")
    (logs_dir / "turns.jsonl").write_text(
        f"{json.dumps(dec_turn.to_dict())}\n{json.dumps(jan_turn.to_dict())}\n", encoding="utf-8"
    )
    (tmpfs_dir / "turns.jsonl").write_text(
        f"{json.dumps(unflushed_dec.to_dict())}\n", encoding="utf-8"
    )

    costs = load_model_costs()
    jan_now = datetime(2026, 1, 3, 8, 0)
    state_path = logs_dir / "monthly_sent.txt"

    def run_monthly(factory: Callable[[str, int, float], FakeSMTPClient]) -> bool:
        return send_monthly_report_if_due(
            cfg,
            costs,
            now=jan_now,
            state_path=state_path,
            smtp_password="app-password",
            smtp_factory=factory,
        )

    def fail_factory(host: str, port: int, timeout: float) -> FakeSMTPClient:
        return FakeSMTPClient(host, port, timeout, fail_on_send=smtplib.SMTPException("transient"))

    with pytest.raises(smtplib.SMTPException, match="transient"):
        run_monthly(fail_factory)
    assert not state_path.exists()

    sent_clients: list[FakeSMTPClient] = []

    def ok_factory(host: str, port: int, timeout: float) -> FakeSMTPClient:
        client = FakeSMTPClient(host, port, timeout)
        sent_clients.append(client)
        return client

    assert run_monthly(ok_factory) is True
    assert len(sent_clients) == 1
    client = sent_clients[0]
    assert client.host == SMTP_HOST
    assert client.port == SMTP_PORT
    assert client.calls == ["ehlo", "starttls", "ehlo", "login", "sendmail", "exit"]
    assert client.tls_context is not None
    assert client.tls_context.verify_mode == ssl.CERT_REQUIRED
    assert client.tls_context.check_hostname is True
    assert "Turns: 2 (Local: 1 [50.0%], Cloud: 1 [50.0%])" in client.sent_messages[0][2]
    assert "assistant_report_2025-12.txt" in client.sent_messages[0][2]
    assert state_path.read_text(encoding="utf-8").strip() == "2025-12"

    assert run_monthly(ok_factory) is False
    assert len(sent_clients) == 1
