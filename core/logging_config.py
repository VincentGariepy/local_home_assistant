from __future__ import annotations

import logging
from pathlib import Path

from core.telemetry import LOGGER_NAME, TurnTelemetry

__all__ = [
    "LOGGER_NAME",
    "configure_logging",
    "format_routing_trace",
]

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _scrub_trace_field(value: str) -> str:
    return " ".join(value.split())


def configure_logging(
    *,
    logs_dir: Path = Path("logs"),
    debug: bool = False,
    dev: bool = False,
) -> logging.Logger:
    logs_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(LOGGER_NAME)

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()

    level = logging.DEBUG if debug else logging.INFO
    logger.setLevel(level)
    logger.propagate = False

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)

    log_filename = "dev_application.log" if dev else "application.log"
    file_handler = logging.FileHandler(logs_dir / log_filename, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    logger.addHandler(stream_handler)
    logger.addHandler(file_handler)
    return logger


def format_routing_trace(turn: TurnTelemetry) -> str:
    if turn.tool_calls:
        tools_summary = ",".join(
            f"{_scrub_trace_field(tc.name)}({tc.duration_ms:.0f}ms:{'ok' if tc.ok else 'err'})"
            for tc in turn.tool_calls
        )
    else:
        tools_summary = "none"

    cue = _scrub_trace_field(turn.cue_matched) if turn.cue_matched else ""
    parts: list[str] = [
        "[ROUTE]",
        f"session={_scrub_trace_field(turn.session_id)}",
        f"tone={turn.tone}",
        f"route={turn.route_taken}",
        f"cue={cue or 'none'}",
        f"model={_scrub_trace_field(turn.model_name)}",
        f"tools={tools_summary}",
        f"tok={turn.prompt_tokens}/{turn.completion_tokens}(think={turn.thinking_tokens})",
    ]

    if turn.stt_ms is not None:
        parts.append(f"stt={turn.stt_ms:.0f}ms")
    if turn.ttft_ms is not None:
        parts.append(f"ttft={turn.ttft_ms:.0f}ms")
    if turn.llm_ms is not None:
        parts.append(f"llm={turn.llm_ms:.0f}ms")
    if turn.tts_ttfa_ms is not None:
        parts.append(f"tts={turn.tts_ttfa_ms:.0f}ms")

    parts.append(f"e2e={turn.e2e_ms:.0f}ms")

    if turn.rss_mb is not None:
        parts.append(f"rss={turn.rss_mb:.1f}MB")
    if turn.soc_temp_c is not None:
        parts.append(f"temp={turn.soc_temp_c:.1f}C")
    if turn.throttled_flags is not None:
        throttled = _scrub_trace_field(turn.throttled_flags)
        if throttled:
            parts.append(f"throttled={throttled}")

    return " ".join(parts)
