from __future__ import annotations

import dataclasses
import logging
import os
import random
import socket
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from audio.tts import (
    FillerCategory,
    TTSEngine,
    filler_wav_path,
    notice_wav_path,
    sanitize_for_speech,
    stream_tts_chunks,
)
from core.config import PromptsConfig, Tone, TonePhrases

__all__ = ["FillerArbitratorProtocol", "FillerPlayer", "SystemdNotifier"]

logger = logging.getLogger(__name__)
_VALID_TONES: frozenset[Tone] = frozenset({"neutral", "sassy"})


class FillerArbitratorProtocol(Protocol):
    async def play_wav(
        self,
        path: Path,
        *,
        gate_capture: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> bool: ...

    async def play_async_f32_stream(
        self,
        chunks: AsyncIterator[NDArray[np.float32]],
        src_rate: int,
        *,
        gate_capture: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> bool: ...


def _resolve_socket_address(raw: str | None) -> str | None:
    if not raw or len(raw) <= 1 or "\0" in raw:
        return None
    if raw.startswith("@"):
        # Linux abstract namespace sockets replace leading '@' with a NUL byte
        return "\0" + raw[1:]
    if raw.startswith("/"):
        return raw
    return None


def _parse_watchdog_interval(
    watchdog_usec: str | None,
    watchdog_pid: str | None,
    pid: int,
) -> float | None:
    target_pid = watchdog_pid.strip() if watchdog_pid is not None else ""
    if target_pid and (
        not target_pid.isascii() or not target_pid.isdigit() or int(target_pid) != pid
    ):
        return None
    cleaned = watchdog_usec.strip() if watchdog_usec is not None else ""
    if not cleaned or not cleaned.isascii() or not cleaned.isdigit():
        return None
    usec = int(cleaned)
    if usec <= 0:
        return None
    # Per sd_watchdog_enabled(3), ping at half the configured watchdog timeout
    return (usec / 1_000_000.0) / 2.0


def _normalize_text(text: str) -> str:
    return " ".join(text.split())


async def _single_token(text: str) -> AsyncIterator[str]:
    yield text


def _build_notice_keys(prompts: PromptsConfig) -> dict[str, str]:
    keys: dict[str, str] = {}
    for field in dataclasses.fields(prompts.notices):
        value: object = getattr(prompts.notices, field.name)
        if isinstance(value, str):
            keys[_normalize_text(value)] = field.name
    return keys


class SystemdNotifier:
    def __init__(
        self,
        notify_socket: str | None = None,
        watchdog_usec: str | None = None,
        watchdog_pid: str | None = None,
        *,
        pid: int | None = None,
    ) -> None:
        current_pid = os.getpid() if pid is None else pid
        if isinstance(current_pid, bool) or not isinstance(current_pid, int) or current_pid <= 0:
            raise ValueError(f"pid must be a positive int, got {current_pid!r}")
        raw_socket = os.environ.get("NOTIFY_SOCKET") if notify_socket is None else notify_socket
        raw_usec = os.environ.get("WATCHDOG_USEC") if watchdog_usec is None else watchdog_usec
        raw_pid = os.environ.get("WATCHDOG_PID") if watchdog_pid is None else watchdog_pid
        self._address = _resolve_socket_address(raw_socket)
        self._watchdog_interval_s = (
            _parse_watchdog_interval(raw_usec, raw_pid, current_pid)
            if self._address is not None
            else None
        )

    @property
    def enabled(self) -> bool:
        return self._address is not None

    @property
    def watchdog_interval_seconds(self) -> float | None:
        return self._watchdog_interval_s

    def notify(self, state: str) -> bool:
        if self._address is None or not state:
            return False
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
                sock.sendto(state.encode("utf-8"), self._address)
        except OSError as exc:
            logger.warning("systemd notify %r failed: %s", state, exc)
            return False
        return True

    def notify_ready(self) -> bool:
        return self.notify("READY=1")

    def notify_watchdog(self) -> bool:
        return self.notify("WATCHDOG=1")

    def notify_stopping(self) -> bool:
        return self.notify("STOPPING=1")


class FillerPlayer:
    def __init__(
        self,
        arbitrator: FillerArbitratorProtocol,
        tts: TTSEngine,
        prompts: PromptsConfig,
        fillers_dir: Path,
        *,
        max_clause_chars: int = 150,
        rng: random.Random | None = None,
    ) -> None:
        if (
            isinstance(max_clause_chars, bool)
            or not isinstance(max_clause_chars, int)
            or max_clause_chars <= 0
        ):
            raise ValueError(f"max_clause_chars must be a positive int, got {max_clause_chars!r}")
        self._arbitrator = arbitrator
        self._tts = tts
        self._fillers_dir = fillers_dir
        self._max_clause_chars = max_clause_chars
        self._rng = random.Random() if rng is None else rng
        self._categories: dict[FillerCategory, TonePhrases] = {
            "greetings": prompts.greetings,
            "tier3_fillers": prompts.tier3_fillers,
            "tier4_fillers": prompts.tier4_fillers,
            "tool_fillers": prompts.tool_fillers,
        }
        self._notice_keys = _build_notice_keys(prompts)
        self._last_index: dict[tuple[FillerCategory, Tone], int] = {}

    def _pick_index(self, category: FillerCategory, tone: Tone, count: int) -> int:
        key = (category, tone)
        if count <= 1:
            self._last_index[key] = 0
            return 0
        previous = self._last_index.get(key)
        if previous is None:
            index = self._rng.randrange(count)
        else:
            index = self._rng.randrange(count - 1)
            if index >= previous:
                index += 1
        self._last_index[key] = index
        return index

    async def _play_or_speak(
        self,
        wav_path: Path | None,
        text: str,
        tone: Tone,
        *,
        gate_capture: bool,
        cancel_event: threading.Event | None,
    ) -> bool:
        if wav_path is not None and wav_path.is_file():
            try:
                return await self._arbitrator.play_wav(
                    wav_path, gate_capture=gate_capture, cancel_event=cancel_event
                )
            except FileNotFoundError:
                # Fall back to live synthesis if a cached WAV is removed between stat and open
                pass
        if not any(ch.isalnum() for ch in sanitize_for_speech(text)):
            return False
        chunks = stream_tts_chunks(
            _single_token(text), self._tts, tone, max_clause_chars=self._max_clause_chars
        )
        try:
            return await self._arbitrator.play_async_f32_stream(
                chunks, self._tts.sample_rate, gate_capture=gate_capture, cancel_event=cancel_event
            )
        finally:
            await chunks.aclose()

    async def play_filler(
        self,
        category: FillerCategory,
        tone: Tone,
        *,
        gate_capture: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        if category not in self._categories:
            raise ValueError(f"invalid filler category: {category!r}")
        if tone not in _VALID_TONES:
            raise ValueError(f"invalid tone: {tone!r}")
        if cancel_event is not None and cancel_event.is_set():
            return False
        phrases = self._categories[category].for_tone(tone)
        index = self._pick_index(category, tone, len(phrases))
        path = filler_wav_path(self._fillers_dir, category, tone, index)
        return await self._play_or_speak(
            path, phrases[index], tone, gate_capture=gate_capture, cancel_event=cancel_event
        )

    async def play_notice(
        self,
        message: str,
        tone: Tone,
        *,
        gate_capture: bool = True,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        if tone not in _VALID_TONES:
            raise ValueError(f"invalid tone: {tone!r}")
        cleaned = _normalize_text(message)
        if not cleaned or (cancel_event is not None and cancel_event.is_set()):
            return False
        key = self._notice_keys.get(cleaned)
        path = notice_wav_path(self._fillers_dir, key, tone) if key is not None else None
        return await self._play_or_speak(
            path, cleaned, tone, gate_capture=gate_capture, cancel_event=cancel_event
        )
