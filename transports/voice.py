from __future__ import annotations

import asyncio
import logging
import math
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol

from audio.tts import FillerCategory
from audio.wake_word import WakeDetection
from core.config import AppConfig, Tone
from core.engine import BackendMode, FillerKind, OnFillerCallback, OnNoticeCallback, TurnOutput
from core.llm_client import OnTokenCallback
from core.telemetry import LOGGER_NAME, TurnSource
from tools.timer_tool import TimerEntry
from transports.voice_io import CaptureResult

__all__ = [
    "TimerSourceProtocol", "VoiceAlarmArbitratorProtocol", "VoiceEngineProtocol",
    "VoiceFillerProtocol", "VoiceIOProtocol", "VoiceNotifierProtocol",
    "VoiceState", "VoiceTransport",
]

logger = logging.getLogger(LOGGER_NAME)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_VALID_BACKENDS: frozenset[BackendMode] = frozenset({"hybrid", "local", "gemini"})
_FILLER_CATEGORY_MAP: dict[FillerKind, FillerCategory] = {
    "tier3": "tier3_fillers", "tier4": "tier4_fillers", "tool": "tool_fillers",
}


class VoiceState(StrEnum):
    STANDBY = "STANDBY"
    WAKE_CHECK = "WAKE_CHECK"
    LISTENING = "LISTENING"
    PROCESSING = "PROCESSING"
    SPEAKING = "SPEAKING"
    FOLLOW_UP = "FOLLOW_UP"
    ALARM_RINGING = "ALARM_RINGING"


class VoiceEngineProtocol(Protocol):
    async def handle_text(
        self, text: str, *, session_id: str = "local", tone: Tone = "neutral",
        source: TurnSource = "console", wake_word: str | None = None,
        backend_override: BackendMode = "hybrid", stt_ms: float | None = None,
        on_token: OnTokenCallback | None = None, on_filler: OnFillerCallback | None = None,
        on_notice: OnNoticeCallback | None = None,
        tts_ttfa_fn: Callable[[], float | None] | None = None,
    ) -> TurnOutput: ...


class VoiceIOProtocol(Protocol):
    @property
    def is_healthy(self) -> bool: ...
    async def wait_for_wake(
        self, *, cancel_event: asyncio.Event | None = None, drain: bool = False,
    ) -> WakeDetection | None: ...
    async def reset_wake_word(self) -> None: ...
    async def listen_utterance(
        self, *, max_listen_seconds: float, wake_check_seconds: float | None = None,
        on_wake_silence: Callable[[], Awaitable[None]] | None = None,
        follow_up: bool = False, cancel_event: asyncio.Event | None = None,
    ) -> CaptureResult: ...
    async def speak_token_stream(
        self, tokens: AsyncIterator[str], tone: Tone, *, gate_capture: bool = True,
        on_first_write: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool: ...


class VoiceFillerProtocol(Protocol):
    async def play_filler(
        self, category: FillerCategory, tone: Tone, *,
        gate_capture: bool = True, cancel_event: threading.Event | None = None,
    ) -> bool: ...
    async def play_notice(
        self, message: str, tone: Tone, *,
        gate_capture: bool = True, cancel_event: threading.Event | None = None,
    ) -> bool: ...


class VoiceAlarmArbitratorProtocol(Protocol):
    async def play_alarm(
        self, path: Path, *,
        max_seconds: float | None = None, cancel_event: threading.Event | None = None,
    ) -> bool: ...
    def cancel_current(self) -> None: ...


class VoiceNotifierProtocol(Protocol):
    @property
    def watchdog_interval_seconds(self) -> float | None: ...
    def notify_ready(self) -> bool: ...
    def notify_watchdog(self) -> bool: ...
    def notify_stopping(self) -> bool: ...


class TimerSourceProtocol(Protocol):
    def pop_expired(self) -> Sequence[TimerEntry]: ...


@dataclass(frozen=True, slots=True)
class _PendingTurn:
    text: str
    stt_ms: float
    tone: Tone
    wake_word: str | None


def _require_positive(name: str, value: float) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")


def _resolve_alarm_path(raw: str) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else _REPO_ROOT / path


async def _cancel_task[T](task: asyncio.Task[T]) -> None:
    if not task.done():
        task.cancel()
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            cancelled = exc
    if not task.cancelled():
        task.exception()
    if cancelled is not None:
        raise cancelled


async def _sleep_or_stop(shutdown: asyncio.Event, delay_s: float) -> bool:
    with suppress(TimeoutError):
        await asyncio.wait_for(shutdown.wait(), timeout=delay_s)
    return shutdown.is_set()


async def _iter_token_queue(queue: asyncio.Queue[str | None]) -> AsyncIterator[str]:
    while (item := await queue.get()) is not None:
        yield item


class _TurnSpeechBridge:
    def __init__(
        self, voice_io: VoiceIOProtocol, fillers: VoiceFillerProtocol,
        arbitrator: VoiceAlarmArbitratorProtocol, *, tone: Tone, shutdown: asyncio.Event,
        clock: Callable[[], float], on_speaking: Callable[[], None],
    ) -> None:
        self._voice_io = voice_io
        self._fillers = fillers
        self._arbitrator = arbitrator
        self._tone = tone
        self._shutdown = shutdown
        self._clock = clock
        self._on_speaking = on_speaking
        self._turn_start = clock()
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.get_ident()
        self._active = True
        self._first_write_ts: float | None = None
        self._token_queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._speak_task: asyncio.Task[bool] | None = None
        self._speak_cancel = threading.Event()
        self.error: BaseException | None = None
        self.failed = asyncio.Event()

    @property
    def has_active_speech(self) -> bool:
        return self._speak_task is not None

    def _mark_speaking(self) -> None:
        if self._active and not self._shutdown.is_set():
            self._on_speaking()

    def _on_first_write(self) -> None:
        if self._first_write_ts is None:
            self._first_write_ts = self._clock()
        if threading.get_ident() == self._loop_thread:
            self._mark_speaking()
        else:
            with suppress(RuntimeError):
                self._loop.call_soon_threadsafe(self._mark_speaking)

    def _on_speak_done(self, task: asyncio.Task[bool]) -> None:
        if not task.cancelled() and (exc := task.exception()) is not None and self.error is None:
            self.error = exc
            self.failed.set()

    def tts_ttfa_ms(self) -> float | None:
        if self._first_write_ts is None:
            return None
        return max(0.0, (self._first_write_ts - self._turn_start) * 1000.0)

    def on_token(self, token: str) -> None:
        if self._shutdown.is_set() or not token:
            return
        if self._speak_task is None:
            # Start TTS lazily on the first spoken token so fillers/notices never deadlock on
            # AudioOutputArbitrator._lock while waiting for LLM output
            if not token.strip():
                return
            task = asyncio.create_task(
                self._voice_io.speak_token_stream(
                    _iter_token_queue(self._token_queue), self._tone, gate_capture=True,
                    on_first_write=self._on_first_write, cancel_event=self._speak_cancel,
                )
            )
            task.add_done_callback(self._on_speak_done)
            self._speak_task = task
        self._token_queue.put_nowait(token)

    async def flush(self, *, cancel: bool = False) -> None:
        if cancel:
            self.cancel_active()
        task = self._speak_task
        if task is None:
            return
        queue = self._token_queue
        cancel_ev = self._speak_cancel
        self._speak_task = None
        self._token_queue = asyncio.Queue()
        self._speak_cancel = threading.Event()
        queue.put_nowait(None)
        if cancel:
            cancel_ev.set()
            await _cancel_task(task)
            return
        try:
            await task
        except BaseException:
            cancel_ev.set()
            self._arbitrator.cancel_current()
            await _cancel_task(task)
            raise

    async def _prepare_clip(self) -> bool:
        if self._shutdown.is_set():
            return False
        await self.flush()
        return not self._shutdown.is_set()

    async def on_filler(self, kind: FillerKind, filler_tone: Tone) -> None:
        if await self._prepare_clip():
            await self._fillers.play_filler(
                _FILLER_CATEGORY_MAP[kind], filler_tone,
                gate_capture=True, cancel_event=self._speak_cancel,
            )

    async def on_notice(self, message: str) -> None:
        if await self._prepare_clip():
            await self._fillers.play_notice(
                message, self._tone, gate_capture=True, cancel_event=self._speak_cancel
            )

    def cancel_active(self) -> None:
        self._speak_cancel.set()
        self._arbitrator.cancel_current()

    def close(self) -> None:
        self._active = False


class VoiceTransport:
    def __init__(
        self,
        cfg: AppConfig, engine: VoiceEngineProtocol, timers: TimerSourceProtocol,
        voice_io: VoiceIOProtocol, fillers: VoiceFillerProtocol,
        arbitrator: VoiceAlarmArbitratorProtocol, notifier: VoiceNotifierProtocol,
        *,
        session_id: str = "local", backend: BackendMode = "hybrid",
        alarm_poll_s: float = 0.25, clock: Callable[[], float] = time.perf_counter,
        on_state_change: Callable[[VoiceState], None] | None = None,
    ) -> None:
        cleaned_session = session_id.strip()
        if not cleaned_session:
            raise ValueError("session_id must be non-empty.")
        if backend not in _VALID_BACKENDS:
            raise ValueError(f"Unsupported backend: {backend!r}")
        _require_positive("alarm_poll_s", alarm_poll_s)
        self._cfg = cfg
        self._engine = engine
        self._timers = timers
        self._voice_io = voice_io
        self._fillers = fillers
        self._arbitrator = arbitrator
        self._notifier = notifier
        self._session_id = cleaned_session
        self._backend: BackendMode = backend
        self._alarm_poll_s = alarm_poll_s
        self._clock = clock
        self._on_state_change = on_state_change
        self._state = VoiceState.STANDBY
        self._tone: Tone = "neutral"
        self._wake_dirty = False
        self._wake_reset_task: asyncio.Task[None] | None = None
        self._pending_alarms: deque[TimerEntry] = deque()
        self._alarm_event = asyncio.Event()
        self._phase_cancel: asyncio.Event | None = None
        self._alarm_cancel: threading.Event | None = None
        self._shutdown_cancel = threading.Event()
        self._active_bridge: _TurnSpeechBridge | None = None

    @property
    def state(self) -> VoiceState:
        return self._state

    def _set_state(self, new_state: VoiceState) -> None:
        if new_state == self._state:
            return
        self._state = new_state
        if self._on_state_change is not None:
            self._on_state_change(new_state)

    @contextmanager
    def _interruptible_phase(self, shutdown: asyncio.Event) -> Iterator[asyncio.Event]:
        phase_cancel = asyncio.Event()
        self._phase_cancel = phase_cancel
        if shutdown.is_set() or self._pending_alarms:
            phase_cancel.set()
        try:
            yield phase_cancel
        finally:
            self._phase_cancel = None

    def _to_pending_turn(
        self, capture: CaptureResult, shutdown: asyncio.Event, *, tone: Tone, wake_word: str | None
    ) -> _PendingTurn | None:
        text = capture.text.strip()
        if shutdown.is_set() or capture.timed_out or capture.interrupted or not text:
            return None
        return _PendingTurn(capture.text, capture.stt_ms, tone, wake_word)

    def _poll_expired_timers(self) -> bool:
        expired = self._timers.pop_expired()
        if not expired:
            return False
        self._pending_alarms.extend(expired)
        self._alarm_event.set()
        return True

    def _drain_alarm_names(self) -> str:
        names = ", ".join(entry.name for entry in self._pending_alarms)
        self._pending_alarms.clear()
        self._alarm_event.clear()
        return names

    async def _await_wake_reset(self, *interrupts: asyncio.Event) -> bool:
        if self._wake_reset_task is None:
            if not self._wake_dirty:
                return True
            if any(ev.is_set() for ev in interrupts):
                return False

            async def _do_reset() -> None:
                # Reset OWW off-loop in STANDBY/pre-mute, never between wake and one-breath STT
                await self._voice_io.reset_wake_word()
                self._wake_dirty = False

            self._wake_reset_task = asyncio.create_task(_do_reset())
        task = self._wake_reset_task
        if not task.done() and any(ev.is_set() for ev in interrupts):
            return False
        wait_tasks = [asyncio.create_task(ev.wait()) for ev in interrupts]
        try:
            done, _ = await asyncio.wait((task, *wait_tasks), return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wt in wait_tasks:
                await _cancel_task(wt)
        if task in done:
            self._wake_reset_task = None
            task.result()
            return not any(ev.is_set() for ev in interrupts)
        return False

    async def run(self, *, stop_event: asyncio.Event | None = None) -> None:
        watchdog_s = self._notifier.watchdog_interval_seconds
        if watchdog_s is not None:
            _require_positive("watchdog_interval_seconds", watchdog_s)

        shutdown = asyncio.Event() if stop_event is None else stop_event
        self._shutdown_cancel = threading.Event()
        if shutdown.is_set():
            self._shutdown_cancel.set()
        self._set_state(VoiceState.STANDBY)
        bg_tasks: list[asyncio.Task[None]] = [
            asyncio.create_task(self._watch_shutdown(shutdown)),
            asyncio.create_task(self._alarm_monitor_loop(shutdown)),
        ]
        if watchdog_s is not None:
            bg_tasks.append(asyncio.create_task(self._watchdog_loop(shutdown, watchdog_s)))

        self._notifier.notify_ready()
        try:
            await self._state_loop(shutdown)
        finally:
            shutdown.set()
            self._shutdown_cancel.set()
            for task in bg_tasks:
                await _cancel_task(task)
            if self._wake_reset_task is not None:
                reset_task = self._wake_reset_task
                self._wake_reset_task = None
                await _cancel_task(reset_task)
            self._phase_cancel = None
            self._alarm_cancel = None
            self._notifier.notify_stopping()

    async def _watch_shutdown(self, shutdown: asyncio.Event) -> None:
        await shutdown.wait()
        self._shutdown_cancel.set()
        if self._phase_cancel is not None:
            self._phase_cancel.set()
        if self._alarm_cancel is not None:
            self._alarm_cancel.set()
        if self._active_bridge is not None:
            self._active_bridge.cancel_active()
        self._arbitrator.cancel_current()

    async def _alarm_monitor_loop(self, shutdown: asyncio.Event) -> None:
        while not shutdown.is_set():
            if self._poll_expired_timers() and (
                self._state in (VoiceState.STANDBY, VoiceState.FOLLOW_UP)
                and self._phase_cancel is not None
            ):
                self._phase_cancel.set()
            if await _sleep_or_stop(shutdown, self._alarm_poll_s):
                return

    async def _watchdog_loop(self, shutdown: asyncio.Event, interval_s: float) -> None:
        while not await _sleep_or_stop(shutdown, interval_s):
            if self._voice_io.is_healthy:
                self._notifier.notify_watchdog()
            else:
                logger.error("Audio health check failed; stopping watchdog and exiting.")
                shutdown.set()
                return

    async def _state_loop(self, shutdown: asyncio.Event) -> None:
        pending_turn: _PendingTurn | None = None
        in_follow_up = False
        while not shutdown.is_set():
            self._poll_expired_timers()
            if pending_turn is not None:
                turn = pending_turn
                pending_turn = None
                output = await self._run_turn(turn, shutdown)
                if output is None:
                    return
                in_follow_up = not (output.ended_chat or output.stopped)
                continue
            if self._pending_alarms:
                in_follow_up = False
                pending_turn = await self._run_alarm_ringing(shutdown)
                continue
            if in_follow_up:
                pending_turn = await self._run_follow_up(shutdown)
                in_follow_up = pending_turn is not None
                continue
            det = await self._run_standby(shutdown)
            if det is not None and not shutdown.is_set():
                pending_turn = await self._listen_after_wake(shutdown, det, greet=True)

    async def _run_standby(self, shutdown: asyncio.Event) -> WakeDetection | None:
        self._set_state(VoiceState.STANDBY)
        if not await self._await_wake_reset(shutdown, self._alarm_event):
            return None
        if shutdown.is_set() or self._pending_alarms:
            return None
        with self._interruptible_phase(shutdown) as phase_cancel:
            det = await self._voice_io.wait_for_wake(cancel_event=phase_cancel)
        if det is None or shutdown.is_set():
            return None
        self._tone = det.entry.tone
        self._wake_dirty = True
        return det

    async def _listen_after_wake(
        self, shutdown: asyncio.Event, det: WakeDetection, *, greet: bool
    ) -> _PendingTurn | None:
        self._set_state(VoiceState.WAKE_CHECK)
        tone = det.entry.tone

        async def _play_greeting() -> None:
            if shutdown.is_set():
                return
            self._set_state(VoiceState.LISTENING)
            await self._fillers.play_filler(
                "greetings", tone, gate_capture=True, cancel_event=self._shutdown_cancel
            )

        capture = await self._voice_io.listen_utterance(
            max_listen_seconds=self._cfg.audio.follow_up_seconds,
            wake_check_seconds=self._cfg.audio.wake_speech_check_seconds,
            on_wake_silence=_play_greeting if greet else None,
            follow_up=False, cancel_event=shutdown,
        )
        return self._to_pending_turn(capture, shutdown, tone=tone, wake_word=det.entry.name)

    async def _run_turn(self, turn: _PendingTurn, shutdown: asyncio.Event) -> TurnOutput | None:
        self._set_state(VoiceState.PROCESSING)
        bridge = _TurnSpeechBridge(
            self._voice_io, self._fillers, self._arbitrator,
            tone=turn.tone, shutdown=shutdown, clock=self._clock,
            on_speaking=lambda: self._set_state(VoiceState.SPEAKING),
        )
        self._active_bridge = bridge
        engine_task = asyncio.create_task(
            self._engine.handle_text(
                turn.text, session_id=self._session_id, tone=turn.tone, source="voice",
                wake_word=turn.wake_word, backend_override=self._backend, stt_ms=turn.stt_ms,
                on_token=bridge.on_token, on_filler=bridge.on_filler,
                on_notice=bridge.on_notice, tts_ttfa_fn=bridge.tts_ttfa_ms,
            )
        )
        stop_task = asyncio.create_task(shutdown.wait())
        fail_task = asyncio.create_task(bridge.failed.wait())
        flush_task: asyncio.Task[None] | None = None
        try:
            done, _ = await asyncio.wait(
                (engine_task, stop_task, fail_task), return_when=asyncio.FIRST_COMPLETED
            )
            if fail_task in done and bridge.error is not None:
                raise bridge.error
            if stop_task in done or shutdown.is_set():
                return None
            output = engine_task.result()
            flush_task = asyncio.create_task(bridge.flush())
            done, _ = await asyncio.wait(
                (flush_task, stop_task), return_when=asyncio.FIRST_COMPLETED
            )
            if stop_task in done or shutdown.is_set():
                return None
            flush_task.result()
            return output
        finally:
            bridge.close()
            self._active_bridge = None
            flush_pending = flush_task is not None and not flush_task.done()
            if bridge.has_active_speech or flush_pending or shutdown.is_set():
                await bridge.flush(cancel=True)
            if flush_task is not None:
                await _cancel_task(flush_task)
            await _cancel_task(engine_task)
            await _cancel_task(fail_task)
            await _cancel_task(stop_task)

    async def _run_follow_up(self, shutdown: asyncio.Event) -> _PendingTurn | None:
        self._set_state(VoiceState.FOLLOW_UP)
        with self._interruptible_phase(shutdown) as phase_cancel:
            capture = await self._voice_io.listen_utterance(
                max_listen_seconds=self._cfg.audio.follow_up_seconds,
                follow_up=True, cancel_event=phase_cancel,
            )
        return self._to_pending_turn(capture, shutdown, tone=self._tone, wake_word=None)

    async def _play_alarm_fallback(
        self, names: str, alarm_path: Path, shutdown: asyncio.Event
    ) -> None:
        if shutdown.is_set():
            return
        logger.warning("Alarm WAV missing at %s; falling back to spoken notice.", alarm_path)
        await self._fillers.play_notice(
            f"Timer done: {names}.", self._tone,
            gate_capture=False, cancel_event=self._shutdown_cancel,
        )

    async def _run_alarm_ringing(self, shutdown: asyncio.Event) -> _PendingTurn | None:
        self._set_state(VoiceState.ALARM_RINGING)
        names = self._drain_alarm_names() or "timer"
        logger.info("Timer alarm ringing: %s", names)
        alarm_path = _resolve_alarm_path(self._cfg.audio.alarm_sound_path)
        if not alarm_path.is_file():
            await self._play_alarm_fallback(names, alarm_path, shutdown)
            return None
        alarm_cancel = threading.Event()
        self._alarm_cancel = alarm_cancel
        wake_cancel = asyncio.Event()

        async def _wait_alarm_wake() -> WakeDetection | None:
            if not await self._await_wake_reset(wake_cancel):
                return None
            return await self._voice_io.wait_for_wake(cancel_event=wake_cancel)

        def _stop_alarm() -> None:
            alarm_cancel.set()
            self._arbitrator.cancel_current()

        alarm_task = asyncio.create_task(
            self._arbitrator.play_alarm(
                alarm_path, max_seconds=self._cfg.audio.alarm_max_seconds, cancel_event=alarm_cancel
            )
        )
        wake_task = asyncio.create_task(_wait_alarm_wake())
        stop_task = asyncio.create_task(shutdown.wait())
        det: WakeDetection | None = None
        missing_wav = False
        try:
            done, _ = await asyncio.wait(
                (alarm_task, wake_task, stop_task), return_when=asyncio.FIRST_COMPLETED
            )
            if stop_task in done or shutdown.is_set():
                return None
            if alarm_task in done:
                try:
                    alarm_task.result()
                except FileNotFoundError:
                    missing_wav = True
            if wake_task in done:
                _stop_alarm()
                det = wake_task.result()
        finally:
            self._alarm_cancel = None
            if not alarm_task.done():
                _stop_alarm()
            wake_cancel.set()
            await _cancel_task(alarm_task)
            await _cancel_task(wake_task)
            await _cancel_task(stop_task)
        if shutdown.is_set():
            return None
        if missing_wav:
            await self._play_alarm_fallback(names, alarm_path, shutdown)
            return None
        self._poll_expired_timers()
        if extra := self._drain_alarm_names():
            logger.info("Coalesced secondary timer alarms during ringing: %s", extra)
        if det is None:
            return None
        self._wake_dirty = True
        self._tone = det.entry.tone
        return await self._listen_after_wake(shutdown, det, greet=False)
