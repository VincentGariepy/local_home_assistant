from __future__ import annotations

import json
import logging
import math
import os
import smtplib
import ssl
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.message import EmailMessage
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Protocol, Self

import yaml

from core.config import TelemetryConfig
from core.logging_config import LOGGER_NAME
from core.telemetry import ErrorTelemetry, RouteTaken, TurnTelemetry

__all__ = [
    "GMAIL_PASSWORD_ENV",
    "SMTP_HOST",
    "SMTP_PORT",
    "SMTP_TIMEOUT_S",
    "LatencyStats",
    "ModelCost",
    "ModelUsageStats",
    "SMTPClient",
    "StatsReport",
    "ToolUsageStats",
    "compute_stats",
    "filter_by_date",
    "format_stats_report",
    "load_jsonl_errors",
    "load_jsonl_turns",
    "load_model_costs",
    "previous_month_range",
    "send_email_report",
    "send_monthly_report_if_due",
]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_LOGGER = logging.getLogger(LOGGER_NAME)

GMAIL_PASSWORD_ENV = "GMAIL_VGARIEPY339_APP_PASSWORD"
SMTP_HOST = "smtp.gmail.com"
SMTP_PORT = 587
SMTP_TIMEOUT_S = 15.0


def _validate_cost(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a float")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{label} must be finite and >= 0, got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class ModelCost:
    input_per_million: float
    output_per_million: float

    def __post_init__(self) -> None:
        for attr in ("input_per_million", "output_per_million"):
            object.__setattr__(self, attr, _validate_cost(getattr(self, attr), attr))


@dataclass(frozen=True, slots=True)
class ModelUsageStats:
    model_name: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int
    estimated_cost_usd: float
    known_pricing: bool


@dataclass(frozen=True, slots=True)
class ToolUsageStats:
    name: str
    calls: int
    errors: int
    mean_duration_ms: float


@dataclass(frozen=True, slots=True)
class LatencyStats:
    count: int
    p50_ms: float | None
    p95_ms: float | None


@dataclass(frozen=True, slots=True)
class StatsReport:
    total_turns: int
    local_turns: int
    cloud_turns: int
    local_pct: float
    cloud_pct: float
    route_counts: Mapping[RouteTaken, int]
    model_usage: tuple[ModelUsageStats, ...]
    total_cost_usd: float
    tool_usage: tuple[ToolUsageStats, ...]
    ttft_ms: LatencyStats
    llm_ms: LatencyStats
    e2e_ms: LatencyStats
    peak_rss_mb: float | None
    peak_soc_temp_c: float | None
    throttled_turns: int
    total_errors: int
    error_counts: Mapping[str, int]
    recent_errors: tuple[ErrorTelemetry, ...]


class SMTPClient(Protocol):
    def ehlo(self) -> object: ...
    def starttls(self, *, context: ssl.SSLContext | None = None) -> object: ...
    def login(self, user: str, password: str) -> object: ...
    def sendmail(self, from_addr: str, to_addrs: str | Sequence[str], msg: str) -> object: ...
    def __enter__(self) -> Self: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> object: ...


def _default_smtp_factory(host: str, port: int, timeout: float) -> SMTPClient:
    return smtplib.SMTP(host, port, timeout=timeout)


def load_model_costs(
    path: Path = _REPO_ROOT / "config/model_costs.yaml",
) -> Mapping[str, ModelCost]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"{path} must be a YAML mapping of model names to pricing")

    costs: dict[str, ModelCost] = {}
    for model_name, entry in raw.items():
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError(f"Invalid model name in {path}: {model_name!r}")
        if not isinstance(entry, dict) or set(entry) != {"input", "output"}:
            raise ValueError(f"{path}[{model_name}] must define exact keys 'input' and 'output'")
        costs[model_name] = ModelCost(
            input_per_million=_validate_cost(entry["input"], f"{model_name}.input"),
            output_per_million=_validate_cost(entry["output"], f"{model_name}.output"),
        )
    return MappingProxyType(costs)


def _candidate_jsonl_paths(path: Path, tmpfs_dir: Path | None) -> list[Path]:
    paths = [path]
    if tmpfs_dir is None:
        return paths
    try:
        same_dir = tmpfs_dir.resolve() == path.parent.resolve()
    except OSError:
        same_dir = False
    if not same_dir:
        paths.append(tmpfs_dir / f"{path.name}.flushing")
        paths.append(tmpfs_dir / path.name)
    return paths


def _load_single_jsonl[T](path: Path, parser: Callable[[Mapping[str, object]], T]) -> list[T]:
    try:
        handle = path.open("r", encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return []

    records: list[T] = []
    with handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
                if not isinstance(parsed, dict):
                    raise TypeError("JSONL entry must be an object")
                records.append(parser(parsed))
            except (json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
                # Tolerate a torn trailing line after sudden Pi power loss
                _LOGGER.warning("Skipping malformed JSONL line %d in %s: %s", line_no, path, exc)
    return records


def load_jsonl_turns(path: Path, *, tmpfs_dir: Path | None = None) -> list[TurnTelemetry]:
    seen_ids: set[str] = set()
    turns: list[TurnTelemetry] = []
    for candidate in _candidate_jsonl_paths(path, tmpfs_dir):
        for turn in _load_single_jsonl(candidate, TurnTelemetry.from_dict):
            if turn.turn_id in seen_ids:
                continue
            seen_ids.add(turn.turn_id)
            turns.append(turn)
    return turns


def load_jsonl_errors(path: Path, *, tmpfs_dir: Path | None = None) -> list[ErrorTelemetry]:
    errors: list[ErrorTelemetry] = []
    for candidate in _candidate_jsonl_paths(path, tmpfs_dir):
        errors.extend(_load_single_jsonl(candidate, ErrorTelemetry.from_dict))
    return errors


def _parse_utc(value: str) -> datetime:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Empty date/timestamp string")
    # astimezone(UTC) treats naive values as local time while preserving explicit offsets across DST
    return datetime.fromisoformat(cleaned).astimezone(UTC)


def filter_by_date[T](
    items: Sequence[T],
    *,
    get_timestamp: Callable[[T], str],
    from_date: str | None = None,
    to_date: str | None = None,
) -> list[T]:
    start = _parse_utc(from_date) if from_date is not None else None
    end = _parse_utc(to_date) if to_date is not None else None
    if start is not None and end is not None and start > end:
        raise ValueError("from_date must be <= to_date")

    filtered: list[T] = []
    for item in items:
        try:
            item_dt = _parse_utc(get_timestamp(item))
        except ValueError as exc:
            _LOGGER.warning("Skipping record with invalid timestamp: %s", exc)
            continue
        if start is not None and item_dt < start:
            continue
        if end is not None and item_dt >= end:
            continue
        filtered.append(item)
    return filtered


def _nearest_rank(sorted_vals: Sequence[float], percentile: float) -> float:
    idx = max(0, min(len(sorted_vals) - 1, math.ceil((percentile / 100.0) * len(sorted_vals)) - 1))
    return sorted_vals[idx]


def _latency_stats(values: Sequence[float]) -> LatencyStats:
    if not values:
        return LatencyStats(count=0, p50_ms=None, p95_ms=None)
    ordered = sorted(values)
    return LatencyStats(
        count=len(ordered),
        p50_ms=_nearest_rank(ordered, 50.0),
        p95_ms=_nearest_rank(ordered, 95.0),
    )


def _is_throttled(flags: str | None) -> bool:
    if flags is None:
        return False
    cleaned = flags.strip()
    if cleaned.lower().startswith("throttled="):
        cleaned = cleaned[len("throttled=") :].strip()
    if not cleaned:
        return False
    try:
        return int(cleaned, 16) != 0
    except ValueError:
        return True


def _aggregate_models(
    turns: Sequence[TurnTelemetry],
    costs: Mapping[str, ModelCost],
) -> tuple[ModelUsageStats, ...]:
    grouped: dict[str, list[TurnTelemetry]] = defaultdict(list)
    for turn in turns:
        has_tokens = bool(turn.prompt_tokens or turn.completion_tokens or turn.thinking_tokens)
        if not has_tokens and (turn.route_taken == "stop" or turn.model_name == "none"):
            continue
        grouped[turn.model_name].append(turn)

    usage: list[ModelUsageStats] = []
    for model_name, items in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        prompt_tok = sum(t.prompt_tokens for t in items)
        comp_tok = sum(t.completion_tokens for t in items)
        think_tok = sum(t.thinking_tokens for t in items)
        pricing = costs.get(model_name)
        if pricing is not None:
            # Gemini bills thinking tokens at the output token rate
            est_cost = (
                prompt_tok * pricing.input_per_million
                + (comp_tok + think_tok) * pricing.output_per_million
            ) / 1_000_000.0
        else:
            est_cost = 0.0
        usage.append(
            ModelUsageStats(
                model_name=model_name,
                calls=len(items),
                prompt_tokens=prompt_tok,
                completion_tokens=comp_tok,
                thinking_tokens=think_tok,
                estimated_cost_usd=est_cost,
                known_pricing=pricing is not None,
            )
        )
    return tuple(usage)


def _aggregate_tools(turns: Sequence[TurnTelemetry]) -> tuple[ToolUsageStats, ...]:
    grouped: dict[str, list[tuple[bool, float]]] = defaultdict(list)
    for turn in turns:
        for tc in turn.tool_calls:
            grouped[tc.name].append((tc.ok, tc.duration_ms))

    return tuple(
        ToolUsageStats(
            name=name,
            calls=len(entries),
            errors=sum(1 for ok, _ in entries if not ok),
            mean_duration_ms=sum(ms for _, ms in entries) / len(entries),
        )
        for name, entries in sorted(grouped.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    )


def compute_stats(
    turns: Sequence[TurnTelemetry],
    errors: Sequence[ErrorTelemetry],
    costs: Mapping[str, ModelCost],
    *,
    recent_error_limit: int = 10,
) -> StatsReport:
    total_turns = len(turns)
    route_counter: Counter[RouteTaken] = Counter(turn.route_taken for turn in turns)
    cloud_turns = route_counter.get("gemini", 0)
    local_turns = total_turns - cloud_turns
    local_pct = (local_turns / total_turns) * 100.0 if total_turns else 0.0
    cloud_pct = (cloud_turns / total_turns) * 100.0 if total_turns else 0.0

    model_usage = _aggregate_models(turns, costs)
    tool_usage = _aggregate_tools(turns)
    rss_vals = [t.rss_mb for t in turns if t.rss_mb is not None]
    temp_vals = [t.soc_temp_c for t in turns if t.soc_temp_c is not None]

    error_counter = Counter(err.error_type for err in errors)
    sorted_errors = dict(sorted(error_counter.items(), key=lambda kv: (-kv[1], kv[0])))
    recent = tuple(errors[-recent_error_limit:]) if recent_error_limit > 0 else ()

    return StatsReport(
        total_turns=total_turns,
        local_turns=local_turns,
        cloud_turns=cloud_turns,
        local_pct=local_pct,
        cloud_pct=cloud_pct,
        route_counts=MappingProxyType(dict(route_counter)),
        model_usage=model_usage,
        total_cost_usd=sum(m.estimated_cost_usd for m in model_usage),
        tool_usage=tool_usage,
        ttft_ms=_latency_stats([t.ttft_ms for t in turns if t.ttft_ms is not None]),
        llm_ms=_latency_stats([t.llm_ms for t in turns if t.llm_ms is not None]),
        e2e_ms=_latency_stats([t.e2e_ms for t in turns]),
        peak_rss_mb=max(rss_vals) if rss_vals else None,
        peak_soc_temp_c=max(temp_vals) if temp_vals else None,
        throttled_turns=sum(1 for t in turns if _is_throttled(t.throttled_flags)),
        total_errors=len(errors),
        error_counts=MappingProxyType(sorted_errors),
        recent_errors=recent,
    )


def _fmt_latency(label: str, stats: LatencyStats) -> str:
    if stats.count == 0 or stats.p50_ms is None or stats.p95_ms is None:
        return f"  {label}: n/a (n=0)"
    return f"  {label}: p50={stats.p50_ms:.0f}ms  p95={stats.p95_ms:.0f}ms  (n={stats.count})"


def format_stats_report(report: StatsReport, *, title: str) -> str:
    model_lines = [
        f"  {m.model_name}: calls={m.calls} in={m.prompt_tokens} out={m.completion_tokens} "
        f"think={m.thinking_tokens} cost=${m.estimated_cost_usd:.4f}"
        f"{'' if m.known_pricing else ' [unpriced]'}"
        for m in report.model_usage
    ] or ["  (none)"]
    tool_lines = [
        f"  {t.name}: calls={t.calls} errors={t.errors} mean={t.mean_duration_ms:.0f}ms"
        for t in report.tool_usage
    ] or ["  (none)"]
    peak_rss = f"{report.peak_rss_mb:.1f} MB" if report.peak_rss_mb is not None else "n/a"
    peak_temp = f"{report.peak_soc_temp_c:.1f} C" if report.peak_soc_temp_c is not None else "n/a"

    lines: list[str] = [
        title,
        "=" * len(title),
        "",
        f"Turns: {report.total_turns} "
        f"(Local: {report.local_turns} [{report.local_pct:.1f}%], "
        f"Cloud: {report.cloud_turns} [{report.cloud_pct:.1f}%])",
    ]
    if report.route_counts:
        lines.append(
            "Routes: " + ", ".join(f"{r}={c}" for r, c in sorted(report.route_counts.items()))
        )

    lines.extend(
        [
            "",
            "Models & Estimated Cost:",
            *model_lines,
            f"  Total Estimated Cost: ${report.total_cost_usd:.4f}",
            "",
            "Tools:",
            *tool_lines,
            "",
            "Latency:",
            _fmt_latency("TTFT", report.ttft_ms),
            _fmt_latency("LLM", report.llm_ms),
            _fmt_latency("E2E", report.e2e_ms),
            "",
            "Pi Health:",
            f"  Peak RSS: {peak_rss}",
            f"  Peak SoC Temp: {peak_temp}",
            f"  Throttled Turns: {report.throttled_turns}",
            "",
            f"Errors: {report.total_errors}",
            *(f"  {err_type}: {count}" for err_type, count in report.error_counts.items()),
        ]
    )
    if report.recent_errors:
        lines.append("  Recent:")
        lines.extend(
            f"    [{err.timestamp}] {err.error_type}: {err.error_message}"
            for err in report.recent_errors
        )
    return "\n".join(lines) + "\n"


def _check_header_value(name: str, value: str) -> None:
    if "\r" in value or "\n" in value:
        raise ValueError(f"{name} must not contain CR or LF characters")


def send_email_report(
    cfg: TelemetryConfig,
    *,
    subject: str,
    body: str,
    attachment_name: str | None = None,
    smtp_password: str | None = None,
    smtp_factory: Callable[[str, int, float], SMTPClient] = _default_smtp_factory,
) -> None:
    _check_header_value("email_from", cfg.email_from)
    _check_header_value("email_to", cfg.email_to)
    _check_header_value("subject", subject)
    if attachment_name is not None:
        _check_header_value("attachment_name", attachment_name)
        if not attachment_name.strip() or "/" in attachment_name or "\\" in attachment_name:
            raise ValueError("attachment_name must be a plain filename without path separators")

    password = os.environ.get(GMAIL_PASSWORD_ENV, "") if smtp_password is None else smtp_password
    if not password.strip():
        raise ValueError(f"Missing Gmail app password (set {GMAIL_PASSWORD_ENV})")

    msg = EmailMessage()
    msg["From"] = cfg.email_from
    msg["To"] = cfg.email_to
    msg["Subject"] = subject
    msg.set_content(body)
    if attachment_name is not None:
        msg.add_attachment(
            body.encode("utf-8"), maintype="text", subtype="plain", filename=attachment_name
        )

    tls_context = ssl.create_default_context()
    with smtp_factory(SMTP_HOST, SMTP_PORT, SMTP_TIMEOUT_S) as client:
        client.ehlo()
        client.starttls(context=tls_context)
        client.ehlo()
        client.login(cfg.email_from, password)
        client.sendmail(cfg.email_from, [cfg.email_to], msg.as_string())


def previous_month_range(now: datetime) -> tuple[str, str, str]:
    local_now = now.astimezone() if now.tzinfo is not None else now
    if local_now.month == 1:
        prev_year, prev_month = local_now.year - 1, 12
    else:
        prev_year, prev_month = local_now.year, local_now.month - 1
    month_key = f"{prev_year:04d}-{prev_month:02d}"
    from_date = f"{prev_year:04d}-{prev_month:02d}-01"
    to_date = f"{local_now.year:04d}-{local_now.month:02d}-01"
    return month_key, from_date, to_date


def send_monthly_report_if_due(
    cfg: TelemetryConfig,
    costs: Mapping[str, ModelCost],
    *,
    now: datetime | None = None,
    state_path: Path | None = None,
    smtp_password: str | None = None,
    smtp_factory: Callable[[str, int, float], SMTPClient] = _default_smtp_factory,
) -> bool:
    effective_now = datetime.now().astimezone() if now is None else now
    month_key, from_date, to_date = previous_month_range(effective_now)
    logs_dir = Path(cfg.logs_dir)
    tmpfs_dir = Path(cfg.tmpfs_dir)
    effective_state_path = logs_dir / "monthly_sent.txt" if state_path is None else state_path

    if effective_state_path.exists():
        state_text = effective_state_path.read_text(encoding="utf-8")
        if month_key in {line.strip() for line in state_text.splitlines()}:
            return False

    turns = filter_by_date(
        load_jsonl_turns(logs_dir / "turns.jsonl", tmpfs_dir=tmpfs_dir),
        get_timestamp=lambda turn: turn.timestamp,
        from_date=from_date,
        to_date=to_date,
    )
    errors = filter_by_date(
        load_jsonl_errors(logs_dir / "errors.jsonl", tmpfs_dir=tmpfs_dir),
        get_timestamp=lambda err: err.timestamp,
        from_date=from_date,
        to_date=to_date,
    )

    report = compute_stats(turns, errors, costs)
    body = format_stats_report(report, title=f"Local Home Assistant Monthly Report ({month_key})")

    send_email_report(
        cfg,
        subject=f"Local Home Assistant Report - {month_key}",
        body=body,
        attachment_name=f"assistant_report_{month_key}.txt",
        smtp_password=smtp_password,
        smtp_factory=smtp_factory,
    )

    # Only persist sent marker after SMTP delivery succeeds so failures retry on next run
    effective_state_path.parent.mkdir(parents=True, exist_ok=True)
    with effective_state_path.open("a", encoding="utf-8") as fh:
        fh.write(f"{month_key}\n")
    return True
