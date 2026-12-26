from __future__ import annotations

import asyncio
import math
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from audio import stt as stt_mod
from audio import tts as tts_mod
from audio.device import CaptureConsumer
from audio.wake_word import WakeDetection
from core.config import AppConfig, Tone

__all__ = [
    "CaptureDeviceProtocol", "CaptureResult", "OutputArbitratorProtocol",
    "STTProviderProtocol", "VoiceIO", "WakeDetectorProtocol",
]


class CaptureDeviceProtocol(Protocol):
    @property
    def is_healthy(self) -> bool: ...

    def set_capture_consumer(
        self, consumer: CaptureConsumer | None, *,
        drain: bool = True, replay_pre_trigger: bool = False,
    ) -> None: ...


class OutputArbitratorProtocol(Protocol):
    async def play_async_f32_stream(
        self, chunks: AsyncIterator[NDArray[np.float32]], src_rate: int, *,
        gate_capture: bool = True, on_first_write: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool: ...


class WakeDetectorProtocol(Protocol):
    def detect(self, pcm_s16: NDArray[np.int16]) -> WakeDetection | None: ...
    def reset(self) -> None: ...


class STTProviderProtocol(Protocol):
    def create_stream(self) -> stt_mod.TranscriptionStream: ...


@runtime_checkable
class _AsyncCloseable(Protocol):
    async def aclose(self) -> None: ...


def _require_pos(name: str, value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _is_set(event: asyncio.Event | threading.Event | None) -> bool:
    return event is not None and event.is_set()


async def _invoke_callback(callback: Callable[[], Awaitable[None]]) -> None:
    await callback()


async def _settle_task[T](task: asyncio.Task[T], *, cancel: bool = False) -> None:
    if cancel and not task.done():
        task.cancel()
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            cancelled = exc
    if not task.cancelled():
        if cancel:
            task.exception()
        else:
            task.result()
    if cancelled is not None:
        raise cancelled


async def _wait_or_cancel[T](
    future: asyncio.Future[T], cancel_event: asyncio.Event | None, timeout: float | None = None
) -> bool:
    cancel_task = asyncio.create_task(cancel_event.wait()) if cancel_event is not None else None
    waiters: tuple[asyncio.Future[T] | asyncio.Task[bool], ...] = (
        (future,) if cancel_task is None else (future, cancel_task)
    )
    try:
        done, _ = await asyncio.wait(waiters, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        return future in done
    finally:
        if cancel_task is not None:
            await _settle_task(cancel_task, cancel=True)


@dataclass(frozen=True, slots=True)
class CaptureResult:
    text: str
    stt_ms: float
    timed_out: bool = False
    interrupted: bool = False


@dataclass(frozen=True, slots=True)
class _CaptureSnapshot:
    error: Exception | None
    records: tuple[stt_mod.LineRecord, ...]
    speech_active: bool
    speech_started_at: float | None
    latest_text: str


@dataclass(frozen=True, slots=True)
class _PhaseOutcome:
    result: CaptureResult | None
    processed: int
    speech_started: bool


class _CaptureSession:
    def __init__(
        self, device: CaptureDeviceProtocol, stream: stt_mod.TranscriptionStream, sample_rate: int,
        loop: asyncio.AbstractEventLoop, clock: Callable[[], float],
        *, drain: bool, replay_pre_trigger: bool,
    ) -> None:
        self._device = device
        self._stream = stream
        self._sample_rate = sample_rate
        self._loop = loop
        self._clock = clock
        # RLock lets synchronous Moonshine listeners inside add_audio()/stop() re-enter cleanly
        self._lock = threading.RLock()
        self._closed = False
        self._speech_active = False
        self._speech_started_at: float | None = None
        self._tracker = stt_mod.StreamTracker(sample_rate=sample_rate)
        self.signal = asyncio.Event()

        self._stream.__enter__()
        started = False
        try:
            self._stream.add_listener(self._on_event)
            self._stream.start()
            started = True
            self._device.set_capture_consumer(
                self._on_frame, drain=drain, replay_pre_trigger=replay_pre_trigger
            )
        except BaseException:
            self._closed = True
            if started:
                with suppress(Exception):
                    self._stream.stop()
            self._stream.__exit__(None, None, None)
            raise

    def _wake_loop(self) -> None:
        with suppress(RuntimeError):
            self._loop.call_soon_threadsafe(self.signal.set)

    def _on_event(self, event: stt_mod.TranscriptEvent | stt_mod.TranscriptErrorEvent) -> None:
        kind = type(event).__name__
        with self._lock:
            self._tracker.handle_event(event)
            if kind == "LineStarted":
                self._speech_active = True
                if self._speech_started_at is None:
                    self._speech_started_at = self._clock()
            elif kind == "LineCompleted":
                self._speech_active = False
                self._speech_started_at = None
                # Clear completed text so capped-utterance fallback never reuses an earlier line
                self._tracker.latest_text = ""
        if kind in ("LineStarted", "LineCompleted", "Error"):
            self._wake_loop()

    def _on_frame(self, pcm_s16: NDArray[np.int16]) -> None:
        chunk_f32 = pcm_s16.astype(np.float32) / 32768.0
        with self._lock:
            if self._closed:
                return
            self._tracker.on_audio_chunk(chunk_f32)
            try:
                self._stream.add_audio(chunk_f32.tolist(), self._sample_rate)
            except Exception as exc:  # Forward Thread 2 STT failures to the awaiting coroutine
                if self._tracker.error is None:
                    self._tracker.error = exc
                self._wake_loop()

    def _stop_and_close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._stream.stop()
            except Exception as exc:  # Preserve primary STT error if teardown stop() also fails
                if self._tracker.error is None:
                    self._tracker.error = exc
            finally:
                self._stream.__exit__(None, None, None)

    async def close(self, *, check_error: bool = False) -> None:
        with self._lock:
            open_now = not self._closed
        if open_now:
            self._device.set_capture_consumer(None, drain=False)
            await _settle_task(asyncio.create_task(asyncio.to_thread(self._stop_and_close)))
        if check_error:
            with self._lock:
                self._tracker.raise_if_error()

    def snapshot(self) -> _CaptureSnapshot:
        with self._lock:
            return _CaptureSnapshot(
                self._tracker.error, tuple(self._tracker.records),
                self._speech_active, self._speech_started_at, self._tracker.latest_text,
            )


class VoiceIO:
    def __init__(
        self, cfg: AppConfig, device: CaptureDeviceProtocol, arbitrator: OutputArbitratorProtocol,
        wake_detector: WakeDetectorProtocol, stt: STTProviderProtocol, tts: tts_mod.TTSEngine,
        *, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._cfg = cfg
        self._device = device
        self._arbitrator = arbitrator
        self._wake_detector = wake_detector
        self._stt = stt
        self._tts = tts
        self._clock = clock

    @property
    def is_healthy(self) -> bool:
        return self._device.is_healthy

    async def wait_for_wake(
        self, *, cancel_event: asyncio.Event | None = None, drain: bool = False
    ) -> WakeDetection | None:
        if _is_set(cancel_event):
            return None
        loop = asyncio.get_running_loop()
        detected: asyncio.Future[WakeDetection] = loop.create_future()
        state_lock = threading.Lock()
        triggered = False

        def _finish(hit: WakeDetection | None, err: Exception | None) -> None:
            if detected.done():
                return
            if err is not None:
                detected.set_exception(err)
            elif hit is not None:
                detected.set_result(hit)

        def _on_frame(pcm_s16: NDArray[np.int16]) -> None:
            nonlocal triggered
            hit: WakeDetection | None = None
            err: Exception | None = None
            with state_lock:
                if triggered:
                    return
                try:
                    hit = self._wake_detector.detect(pcm_s16)
                except Exception as exc:  # Propagate Thread 2 detector faults instead of hanging
                    err = exc
                if hit is None and err is None:
                    return
                triggered = True
                # Detach without draining so post-wake audio stays available for one-breath STT
                self._device.set_capture_consumer(None, drain=False)
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_finish, hit, err)

        self._device.set_capture_consumer(_on_frame, drain=drain)
        try:
            got_hit = await _wait_or_cancel(detected, cancel_event)
            if _is_set(cancel_event) or not got_hit or detected.cancelled():
                return None
            return detected.result()
        finally:
            with state_lock:
                detach = not triggered
                triggered = True
            if detach:
                self._device.set_capture_consumer(None, drain=False)
            if not detected.done():
                detected.cancel()
            elif not detected.cancelled():
                detected.exception()

    async def reset_wake_word(self) -> None:
        # openwakeword.Model.reset() runs ~4 s of synchronous ONNX inference on Pi 5
        await asyncio.to_thread(self._wake_detector.reset)

    def _ms(self, started_at: float) -> float:
        return max(0.0, (self._clock() - started_at) * 1000.0)

    def _interrupted(self, started_at: float) -> CaptureResult:
        return CaptureResult(text="", stt_ms=self._ms(started_at), interrupted=True)

    def _open_session(self, *, drain: bool, replay_pre_trigger: bool) -> _CaptureSession:
        return _CaptureSession(
            self._device, self._stt.create_stream(), self._cfg.audio.sample_rate,
            asyncio.get_running_loop(), self._clock,
            drain=drain, replay_pre_trigger=replay_pre_trigger,
        )

    def _extract_accepted(self, records: tuple[stt_mod.LineRecord, ...], *, follow_up: bool) -> str:
        stt_cfg = self._cfg.stt
        accepted: list[str] = []
        for rec in records:
            cleaned = stt_mod.strip_wake_residue(rec.text)
            if not cleaned:
                continue
            if follow_up and not stt_mod.is_follow_up_speech(
                rec.rms, rec.duration_s, cleaned,
                rms_threshold=stt_cfg.follow_up_rms_threshold,
                min_duration_s=stt_cfg.follow_up_min_duration_seconds,
            ):
                continue
            accepted.append(cleaned)
        return " ".join(accepted)

    async def _run_phase(
        self, session: _CaptureSession, listen_start: float, deadline: float, processed: int,
        *, follow_up: bool, wake_check: bool, cancel_event: asyncio.Event | None,
    ) -> _PhaseOutcome:
        max_utt_s = self._cfg.stt.max_utterance_seconds
        text = ""
        capped = False
        while True:
            session.signal.clear()
            if _is_set(cancel_event):
                return _PhaseOutcome(self._interrupted(listen_start), processed, False)
            snap = session.snapshot()
            if snap.error is not None:
                await session.close(check_error=True)
            if len(snap.records) > processed:
                text = self._extract_accepted(snap.records[processed:], follow_up=follow_up)
                processed = len(snap.records)
                if text:
                    break
            if not wake_check and snap.speech_active and snap.speech_started_at is not None:
                capped = True
                active_deadline = snap.speech_started_at + max_utt_s
            else:
                capped = False
                active_deadline = deadline
            remaining = active_deadline - self._clock()
            if remaining <= 0.0:
                if wake_check and snap.speech_active:
                    return _PhaseOutcome(None, processed, True)
                break
            sig_task = asyncio.create_task(session.signal.wait())
            try:
                await _wait_or_cancel(sig_task, cancel_event, timeout=remaining)
            finally:
                await _settle_task(sig_task, cancel=True)

        await session.close(check_error=True)
        if _is_set(cancel_event):
            return _PhaseOutcome(self._interrupted(listen_start), processed, False)
        final_snap = session.snapshot()
        flushed = self._extract_accepted(final_snap.records[processed:], follow_up=follow_up)
        processed = len(final_snap.records)
        parts = [part for part in (text, flushed) if part]
        if not parts and capped and not follow_up:
            fallback = stt_mod.strip_wake_residue(final_snap.latest_text)
            if fallback:
                parts.append(fallback)
        final = " ".join(parts)
        if wake_check and not final:
            return _PhaseOutcome(None, processed, False)
        res = CaptureResult(text=final, stt_ms=self._ms(listen_start), timed_out=not final)
        return _PhaseOutcome(res, processed, False)

    async def listen_utterance(
        self, *, max_listen_seconds: float, wake_check_seconds: float | None = None,
        on_wake_silence: Callable[[], Awaitable[None]] | None = None,
        follow_up: bool = False, cancel_event: asyncio.Event | None = None,
    ) -> CaptureResult:
        _require_pos("max_listen_seconds", max_listen_seconds)
        if wake_check_seconds is not None:
            _require_pos("wake_check_seconds", wake_check_seconds)
        elif on_wake_silence is not None:
            raise ValueError("on_wake_silence requires wake_check_seconds to be set")
        if _is_set(cancel_event):
            return CaptureResult(text="", stt_ms=0.0, interrupted=True)

        use_wake = wake_check_seconds is not None
        session = self._open_session(drain=not use_wake, replay_pre_trigger=use_wake)
        listen_start = self._clock()
        processed = 0
        try:
            if wake_check_seconds is not None:
                wake_out = await self._run_phase(
                    session, listen_start, listen_start + wake_check_seconds, processed,
                    follow_up=follow_up, wake_check=True, cancel_event=cancel_event,
                )
                processed = wake_out.processed
                if wake_out.result is not None:
                    return wake_out.result
                if not wake_out.speech_started:
                    if on_wake_silence is None:
                        return CaptureResult(text="", stt_ms=self._ms(listen_start), timed_out=True)
                    if not _is_set(cancel_event):
                        greet_task = asyncio.create_task(_invoke_callback(on_wake_silence))
                        completed = False
                        try:
                            completed = await _wait_or_cancel(greet_task, cancel_event)
                        finally:
                            await _settle_task(greet_task, cancel=not completed)
                    if _is_set(cancel_event):
                        return self._interrupted(listen_start)
                    session = self._open_session(drain=True, replay_pre_trigger=False)
                    listen_start = self._clock()
                    processed = 0

            outcome = await self._run_phase(
                session, listen_start, listen_start + max_listen_seconds, processed,
                follow_up=follow_up, wake_check=False, cancel_event=cancel_event,
            )
            if outcome.result is None:
                raise RuntimeError("Listen phase completed without producing a CaptureResult")
            return outcome.result
        finally:
            await session.close()

    async def speak_token_stream(
        self, tokens: AsyncIterator[str], tone: Tone, *,
        gate_capture: bool = True, on_first_write: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        try:
            if _is_set(cancel_event):
                return False
            chunks = tts_mod.stream_tts_chunks(
                tokens, self._tts, tone, max_clause_chars=self._cfg.tts.max_clause_chars
            )
            return await self._arbitrator.play_async_f32_stream(
                chunks, self._tts.sample_rate, gate_capture=gate_capture,
                on_first_write=on_first_write, cancel_event=cancel_event,
            )
        finally:
            if isinstance(tokens, _AsyncCloseable):
                # Close upstream token stream even if cancelled before stream_tts_chunks starts
                await _settle_task(asyncio.create_task(tokens.aclose()))
