from __future__ import annotations

import math
import re
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol, cast, runtime_checkable

import numpy as np
import onnxruntime  # type: ignore[import-untyped]  # noqa: F401  # must load before moonshine_voice
from numpy.typing import NDArray

from core.config import STTConfig

# Trailing hyphen requires following space so negative numbers like "-12 degrees" survive intact
_DASHES = "\u2014\u2013"
_WAKE_RESIDUE_RE = re.compile(
    rf"^[\s,.;:!?\"'-]*(?:hey[\s,.;:!?{_DASHES}-]+)?(?:jarvis|babe)\b"
    rf"[\s,.;:!?{_DASHES}]*(?:-\s+[\s,.;:!?{_DASHES}]*)?",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[a-z0-9']+")
_FOLLOW_UP_FILLERS = frozenset({
    "uh", "um", "hmm", "hm", "mm", "mmm", "oh", "ah", "huh", "er", "erm", "uhh", "umm", "mhm",
})
_FOLLOW_UP_EXEMPTIONS = frozenset(
    {"stop", "thanks", "thank you", "yes", "no", "yeah", "cancel", "bye", "done"}
)


class TranscriptLine(Protocol):
    text: str
    start_time: float
    duration: float
    audio_data: Sequence[float] | None


@runtime_checkable
class TranscriptEvent(Protocol):
    line: TranscriptLine | None


@runtime_checkable
class TranscriptErrorEvent(Protocol):
    error: object


class TranscriptionStream(AbstractContextManager["TranscriptionStream"], Protocol):
    def add_listener(
        self, listener: Callable[[TranscriptEvent | TranscriptErrorEvent], None]
    ) -> None: ...
    def start(self) -> None: ...
    def add_audio(self, audio_data: list[float], sample_rate: int = 16000) -> None: ...
    def stop(self) -> object: ...


class TranscriberProtocol(AbstractContextManager["TranscriberProtocol"], Protocol):
    def create_stream(self) -> TranscriptionStream: ...
    def close(self) -> None: ...


@dataclass(frozen=True, slots=True)
class LineRecord:
    text: str
    duration_s: float
    rms: float
    completed_at: float


def strip_wake_residue(text: str) -> str:
    cleaned = text.strip()
    while (updated := _WAKE_RESIDUE_RE.sub("", cleaned, count=1).strip()) != cleaned:
        cleaned = updated
    return cleaned


def is_follow_up_speech(
    rms: float, duration_s: float, text: str, *, rms_threshold: float, min_duration_s: float
) -> bool:
    if rms < rms_threshold or duration_s <= 0.0:
        return False
    words = _WORD_RE.findall(text.lower())
    if not words:
        return False
    if " ".join(words) in _FOLLOW_UP_EXEMPTIONS:
        return True
    if duration_s < min_duration_s:
        return False
    return not (len(words) <= 2 and all(w in _FOLLOW_UP_FILLERS for w in words))


def _array_rms(samples: NDArray[np.float32]) -> float:
    return math.sqrt(float(np.dot(samples, samples)) / samples.size) if samples.size > 0 else 0.0


class StreamTracker:
    def __init__(self, sample_rate: int = 16000) -> None:
        self._sr = sample_rate
        self.started_at: float | None = None
        self.saw_line_started = False
        self.latest_text = ""
        self.records: list[LineRecord] = []
        self.events: list[str] = []
        self.error: Exception | None = None
        self.peak_rms = 0.0
        self._chunks: list[NDArray[np.float32]] = []

    def on_audio_chunk(self, chunk: NDArray[np.float32]) -> None:
        self._chunks.append(chunk)
        self.peak_rms = max(self.peak_rms, _array_rms(chunk))

    def _line_rms(self, line: TranscriptLine) -> float:
        if line.audio_data:
            return _array_rms(np.asarray(line.audio_data, dtype=np.float32))
        if not self._chunks:
            return 0.0
        buf = np.concatenate(self._chunks)
        lo = max(0, round(line.start_time * self._sr))
        hi = min(buf.size, max(lo, round((line.start_time + line.duration) * self._sr)))
        return _array_rms(buf[lo:hi])

    def handle_event(self, event: TranscriptEvent | TranscriptErrorEvent) -> None:
        now = time.perf_counter()
        kind = type(event).__name__
        if kind == "Error":
            err = event.error if isinstance(event, TranscriptErrorEvent) else None
            err_exc = (
                err if isinstance(err, Exception) else RuntimeError(f"STT stream error: {err!r}")
            )
            if self.error is None:
                self.error = err_exc
            self.events.append(f"Error:{err!r}")
        elif kind == "LineStarted":
            self.saw_line_started = True
            if self.started_at is None:
                self.started_at = now
            self.events.append(kind)
        elif (
            kind in ("LineTextChanged", "LineCompleted")
            and isinstance(event, TranscriptEvent)
            and event.line is not None
        ):
            line = event.line
            self.latest_text = str(line.text)
            self.events.append(f"{kind}:{self.latest_text!r}")
            if kind == "LineCompleted":
                rec = LineRecord(self.latest_text, float(line.duration), self._line_rms(line), now)
                self.records.append(rec)

    def full_text(self) -> str:
        return " ".join(r.text for r in self.records).strip() or self.latest_text.strip()

    def final_ms(self, t0: float) -> float:
        end = self.records[-1].completed_at if self.records else time.perf_counter()
        return (end - t0) * 1000.0

    def raise_if_error(self) -> None:
        if self.error is not None:
            raise self.error


class MoonshineSTT:
    def __init__(self, cfg: STTConfig) -> None:
        import moonshine_voice  # type: ignore[import-untyped]

        arch_req = getattr(moonshine_voice.ModelArch, cfg.model_arch)
        model_path, arch = moonshine_voice.get_model_for_language(cfg.language, arch_req)
        self._transcriber = cast(
            TranscriberProtocol,
            moonshine_voice.Transcriber(
                model_path, model_arch=arch, update_interval=cfg.update_interval
            ),
        )

    def create_stream(self) -> TranscriptionStream:
        return self._transcriber.create_stream()

    def close(self) -> None:
        self._transcriber.close()

    def __enter__(self) -> MoonshineSTT:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
