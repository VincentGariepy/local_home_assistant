from __future__ import annotations

import json
import logging
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Literal, Self

from core.config import TelemetryConfig, Tone

__all__ = [
    "LOGGER_NAME",
    "ErrorTelemetry",
    "PiHealth",
    "RouteTaken",
    "TelemetryWriter",
    "ToolCallMetric",
    "TurnSource",
    "TurnTelemetry",
    "local_timestamp",
    "read_pi_health",
]

LOGGER_NAME = "local_assistant"
_LOGGER = logging.getLogger(LOGGER_NAME)

_DEFAULT_PROC_STATUS = Path("/proc/self/status")
_DEFAULT_THERMAL = Path("/sys/class/thermal/thermal_zone0/temp")
_DEFAULT_THROTTLED = Path("/sys/devices/platform/soc/soc:firmware/get_throttled")
_DEFAULT_HWMON_ROOT = Path("/sys/class/hwmon")

type TurnSource = Literal["voice", "console", "web", "discord"]
type RouteTaken = Literal[
    "local_balanced",
    "local_quality",
    "gemini",
    "gemini_fallback_local",
    "stop",
]

_TURN_SOURCES: dict[str, TurnSource] = {
    "voice": "voice",
    "console": "console",
    "web": "web",
    "discord": "discord",
}
_TONES: dict[str, Tone] = {"neutral": "neutral", "sassy": "sassy"}
_ROUTES: dict[str, RouteTaken] = {
    "local_balanced": "local_balanced",
    "local_quality": "local_quality",
    "gemini": "gemini",
    "gemini_fallback_local": "gemini_fallback_local",
    "stop": "stop",
}


def local_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _check_non_neg_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


def _check_finite_float(name: str, value: float | None, *, non_negative: bool = True) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a float")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if non_negative and fval < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")


def _req_str(data: Mapping[str, object], key: str) -> str:
    value = data[key]
    if not isinstance(value, str):
        raise TypeError(f"{key} must be a str")
    return value


def _opt_str(data: Mapping[str, object], key: str) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{key} must be a str or None")
    return value


def _req_bool(data: Mapping[str, object], key: str, *, default: bool | None = None) -> bool:
    if key not in data and default is not None:
        return default
    value = data[key]
    if not isinstance(value, bool):
        raise TypeError(f"{key} must be a bool")
    return value


def _req_int(data: Mapping[str, object], key: str, *, default: int | None = None) -> int:
    if key not in data and default is not None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{key} must be an int")
    return value


def _req_float(data: Mapping[str, object], key: str, *, default: float | None = None) -> float:
    if key not in data and default is not None:
        return default
    value = data[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{key} must be a float")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{key} must be finite, got {value!r}")
    return fval


def _opt_float(data: Mapping[str, object], key: str) -> float | None:
    return None if data.get(key) is None else _req_float(data, key)


def _req_lookup[T](data: Mapping[str, object], key: str, allowed: Mapping[str, T]) -> T:
    raw = _req_str(data, key)
    if raw not in allowed:
        raise ValueError(f"{key} must be one of {sorted(allowed)}, got {raw!r}")
    return allowed[raw]


@dataclass(frozen=True, slots=True)
class ToolCallMetric:
    name: str
    duration_ms: float
    ok: bool
    mutating: bool = False

    def __post_init__(self) -> None:
        _check_finite_float("duration_ms", self.duration_ms)

    def to_dict(self) -> dict[str, object]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ToolCallMetric:
        return cls(
            name=_req_str(data, "name"),
            duration_ms=_req_float(data, "duration_ms"),
            ok=_req_bool(data, "ok"),
            mutating=_req_bool(data, "mutating", default=False),
        )


@dataclass(frozen=True, slots=True)
class TurnTelemetry:
    timestamp: str
    turn_id: str
    session_id: str
    source: TurnSource
    tone: Tone
    route_taken: RouteTaken
    model_name: str
    wake_word: str | None = None
    cue_matched: str | None = None
    thinking_enabled: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    tool_calls: tuple[ToolCallMetric, ...] = ()
    stt_ms: float | None = None
    ttft_ms: float | None = None
    llm_ms: float | None = None
    tts_ttfa_ms: float | None = None
    e2e_ms: float = 0.0
    rss_mb: float | None = None
    soc_temp_c: float | None = None
    throttled_flags: str | None = None
    ended_chat: bool = False
    user_preview: str = ""
    assistant_preview: str = ""

    def __post_init__(self) -> None:
        _check_non_neg_int("prompt_tokens", self.prompt_tokens)
        _check_non_neg_int("completion_tokens", self.completion_tokens)
        _check_non_neg_int("thinking_tokens", self.thinking_tokens)
        _check_finite_float("stt_ms", self.stt_ms)
        _check_finite_float("ttft_ms", self.ttft_ms)
        _check_finite_float("llm_ms", self.llm_ms)
        _check_finite_float("tts_ttfa_ms", self.tts_ttfa_ms)
        _check_finite_float("e2e_ms", self.e2e_ms)
        _check_finite_float("rss_mb", self.rss_mb)
        _check_finite_float("soc_temp_c", self.soc_temp_c, non_negative=False)

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {f.name: getattr(self, f.name) for f in fields(self)}
        result["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TurnTelemetry:
        raw_tools = data.get("tool_calls", [])
        if not isinstance(raw_tools, list):
            raise TypeError("tool_calls must be a list")
        parsed_tools: list[ToolCallMetric] = []
        for idx, item in enumerate(raw_tools):
            if not isinstance(item, Mapping):
                raise TypeError(f"tool_calls[{idx}] must be a mapping")
            parsed_tools.append(ToolCallMetric.from_dict(item))

        return cls(
            timestamp=_req_str(data, "timestamp"),
            turn_id=_req_str(data, "turn_id"),
            session_id=_req_str(data, "session_id"),
            source=_req_lookup(data, "source", _TURN_SOURCES),
            tone=_req_lookup(data, "tone", _TONES),
            route_taken=_req_lookup(data, "route_taken", _ROUTES),
            model_name=_req_str(data, "model_name"),
            wake_word=_opt_str(data, "wake_word"),
            cue_matched=_opt_str(data, "cue_matched"),
            thinking_enabled=_req_bool(data, "thinking_enabled", default=False),
            prompt_tokens=_req_int(data, "prompt_tokens", default=0),
            completion_tokens=_req_int(data, "completion_tokens", default=0),
            thinking_tokens=_req_int(data, "thinking_tokens", default=0),
            tool_calls=tuple(parsed_tools),
            stt_ms=_opt_float(data, "stt_ms"),
            ttft_ms=_opt_float(data, "ttft_ms"),
            llm_ms=_opt_float(data, "llm_ms"),
            tts_ttfa_ms=_opt_float(data, "tts_ttfa_ms"),
            e2e_ms=_req_float(data, "e2e_ms", default=0.0),
            rss_mb=_opt_float(data, "rss_mb"),
            soc_temp_c=_opt_float(data, "soc_temp_c"),
            throttled_flags=_opt_str(data, "throttled_flags"),
            ended_chat=_req_bool(data, "ended_chat", default=False),
            user_preview=_opt_str(data, "user_preview") or "",
            assistant_preview=_opt_str(data, "assistant_preview") or "",
        )


@dataclass(frozen=True, slots=True)
class ErrorTelemetry:
    timestamp: str
    turn_id: str | None
    session_id: str | None
    error_type: str
    error_message: str
    context: Mapping[str, str] = MappingProxyType({})

    def __post_init__(self) -> None:
        # Always copy so a caller-held MappingProxyType cannot mutate through its backing dict
        copied: dict[str, str] = {}
        for key, value in self.context.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("context keys and values must be str")
            copied[key] = value
        object.__setattr__(self, "context", MappingProxyType(copied))

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {f.name: getattr(self, f.name) for f in fields(self)}
        result["context"] = dict(self.context)
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> ErrorTelemetry:
        raw_ctx = data.get("context", {})
        if not isinstance(raw_ctx, Mapping):
            raise TypeError("context must be a mapping")
        context: dict[str, str] = {}
        for key, value in raw_ctx.items():
            if not isinstance(key, str) or not isinstance(value, str):
                raise TypeError("context keys and values must be str")
            context[key] = value

        return cls(
            timestamp=_req_str(data, "timestamp"),
            turn_id=_opt_str(data, "turn_id"),
            session_id=_opt_str(data, "session_id"),
            error_type=_req_str(data, "error_type"),
            error_message=_req_str(data, "error_message"),
            context=context,
        )


@dataclass(frozen=True, slots=True)
class PiHealth:
    rss_mb: float | None
    soc_temp_c: float | None
    throttled_flags: str | None


def _read_rss_mb(proc_status_path: Path) -> float | None:
    try:
        text = proc_status_path.read_text(encoding="utf-8")
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) < 2:
                return None
            try:
                kb = float(parts[1])
            except ValueError:
                return None
            return round(kb / 1024.0, 2) if math.isfinite(kb) and kb >= 0.0 else None
    return None


def _read_soc_temp_c(thermal_path: Path) -> float | None:
    try:
        millideg = float(thermal_path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return round(millideg / 1000.0, 2) if math.isfinite(millideg) else None


def _read_throttled_flags(throttled_path: Path) -> str | None:
    try:
        raw = throttled_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return raw or None


def _read_hwmon_volt_alarm(hwmon_root: Path) -> str | None:
    try:
        candidates = sorted(hwmon_root.glob("hwmon*"))
    except OSError:
        return None
    for hw_dir in candidates:
        try:
            if (hw_dir / "name").read_text(encoding="utf-8").strip() != "rpi_volt":
                continue
            raw = (hw_dir / "in0_lcrit_alarm").read_text(encoding="utf-8").strip()
            return raw or None
        except OSError:
            continue
    return None


def read_pi_health(
    *,
    proc_status_path: Path = _DEFAULT_PROC_STATUS,
    thermal_path: Path = _DEFAULT_THERMAL,
    throttled_path: Path = _DEFAULT_THROTTLED,
    hwmon_root: Path | None = _DEFAULT_HWMON_ROOT,
) -> PiHealth:
    flags = _read_throttled_flags(throttled_path)
    if flags is None and hwmon_root is not None:
        # Pi 5 Debian 13 uses rpi_volt hwmon when firmware get_throttled is absent
        flags = _read_hwmon_volt_alarm(hwmon_root)
    return PiHealth(
        rss_mb=_read_rss_mb(proc_status_path),
        soc_temp_c=_read_soc_temp_c(thermal_path),
        throttled_flags=flags,
    )


def _append_line(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line)


class TelemetryWriter:
    def __init__(
        self,
        cfg: TelemetryConfig,
        *,
        dev: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._flush_interval = cfg.flush_interval_seconds
        self._clock = clock
        self._logs_dir = Path(cfg.logs_dir)
        self._tmpfs_dir = Path(cfg.tmpfs_dir)
        try:
            self._use_tmpfs = self._tmpfs_dir.resolve() != self._logs_dir.resolve()
        except OSError:
            self._use_tmpfs = True
        prefix = "dev_" if dev else ""
        self._turns_filename = f"{prefix}turns.jsonl"
        self._errors_filename = f"{prefix}errors.jsonl"
        self._last_flush_at = self._clock()
        self._lock = threading.Lock()

    @property
    def turns_log_path(self) -> Path:
        return self._logs_dir / self._turns_filename

    @property
    def errors_log_path(self) -> Path:
        return self._logs_dir / self._errors_filename

    def record_turn(self, turn: TurnTelemetry) -> None:
        self._append_record(self._turns_filename, turn.to_dict())

    def record_error(self, error: ErrorTelemetry) -> None:
        self._append_record(self._errors_filename, error.to_dict())

    def flush(self) -> int:
        with self._lock:
            return self._flush_locked()

    def close(self) -> int:
        return self.flush()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _append_record(self, filename: str, payload: Mapping[str, object]) -> None:
        line = (
            json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        )
        with self._lock:
            if not self._use_tmpfs:
                _append_line(self._logs_dir / filename, line)
                return
            try:
                _append_line(self._tmpfs_dir / filename, line)
            except OSError:
                # Fall back directly to persistent logs when tmpfs is unavailable
                _append_line(self._logs_dir / filename, line)
                return
            if self._clock() - self._last_flush_at >= self._flush_interval:
                self._flush_locked()

    def _flush_locked(self) -> int:
        self._last_flush_at = self._clock()
        if not self._use_tmpfs:
            return 0
        flushed = self._drain_file(self._turns_filename)
        flushed += self._drain_file(self._errors_filename)
        return flushed

    def _drain_file(self, filename: str) -> int:
        buf_path = self._tmpfs_dir / filename
        staging_path = self._tmpfs_dir / f"{filename}.flushing"
        dest_path = self._logs_dir / filename
        flushed = 0

        try:
            # Finish any staging file left by an interrupted flush before renaming new data
            if staging_path.exists():
                flushed += self._append_staging_to_dest(staging_path, dest_path)
            if not buf_path.exists():
                return flushed
            buf_path.replace(staging_path)
            flushed += self._append_staging_to_dest(staging_path, dest_path)
        except OSError as exc:
            _LOGGER.warning("Telemetry flush deferred for %s: %s", filename, exc)
        return flushed

    def _append_staging_to_dest(self, staging_path: Path, dest_path: Path) -> int:
        content = staging_path.read_text(encoding="utf-8", errors="replace")
        lines = [line for line in content.splitlines() if line.strip()]
        if lines:
            self._logs_dir.mkdir(parents=True, exist_ok=True)
            with dest_path.open("a", encoding="utf-8") as fh:
                fh.write("\n".join(lines) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        staging_path.unlink(missing_ok=True)
        return len(lines)
