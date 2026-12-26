from __future__ import annotations

import asyncio
import inspect
import logging
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from audio.wake_word import WakeDetection
from core import engine as eng_mod
from core.config import Tone, load_config
from core.llm_client import OnTokenCallback
from core.telemetry import LOGGER_NAME, TurnSource, TurnTelemetry
from tools.timer_tool import TimerEntry
from transports import voice as voice_mod
from transports.voice import VoiceState, VoiceTransport
from transports.voice_io import CaptureResult

if TYPE_CHECKING:
    from audio.output import AudioOutputArbitrator
    from audio.tts import FillerCategory
    from tools.timer_tool import TimerManager
    from transports.voice_io import VoiceIO
    from transports.voice_support import FillerPlayer, SystemdNotifier

    def _check_protocols(
        engine: eng_mod.AssistantEngine, vio: VoiceIO, fillers: FillerPlayer,
        arb: AudioOutputArbitrator, notifier: SystemdNotifier, timers: TimerManager,
    ) -> tuple[
        voice_mod.VoiceEngineProtocol, voice_mod.VoiceIOProtocol, voice_mod.VoiceFillerProtocol,
        voice_mod.VoiceAlarmArbitratorProtocol, voice_mod.VoiceNotifierProtocol,
        voice_mod.TimerSourceProtocol,
    ]:
        return engine, vio, fillers, arb, notifier, timers

_CFG = load_config()
_JARVIS = WakeDetection(entry=_CFG.wake_words.entries[0], score=0.95)
_BABE = WakeDetection(entry=_CFG.wake_words.entries[1], score=0.92)


async def _await_if_needed(res: Awaitable[None] | None) -> None:
    if inspect.isawaitable(res):
        await res


async def _wait_cancel(cancel: asyncio.Event | None) -> WakeDetection | None:
    assert cancel is not None
    await cancel.wait()
    return None


async def _hang_until_cancelled(flag: asyncio.Event) -> eng_mod.TurnOutput:
    try:
        await asyncio.Event().wait()
    except asyncio.CancelledError:
        flag.set()
        raise
    return _out()


def _out(
    text: str = "ok", *, ended_chat: bool = False, stopped: bool = False
) -> eng_mod.TurnOutput:
    tel = TurnTelemetry(
        "2026-12-26T12:00:00+00:00", "t1", "local", "voice", "neutral", "local_balanced", "LFM3"
    )
    return eng_mod.TurnOutput(text=text, ended_chat=ended_chat, stopped=stopped, telemetry=tel)


@dataclass(frozen=True, slots=True)
class _ListenCtx:
    follow_up: bool
    on_silence: Callable[[], Awaitable[None]] | None
    cancel: asyncio.Event


@dataclass(frozen=True, slots=True)
class _TurnCtx:
    tone: Tone
    on_token: OnTokenCallback
    on_filler: eng_mod.OnFillerCallback
    on_notice: eng_mod.OnNoticeCallback
    ttfa: Callable[[], float | None]


type _WakeStep = WakeDetection | Callable[[asyncio.Event | None], Awaitable[WakeDetection | None]]
type _ListenStep = CaptureResult | Callable[[_ListenCtx], Awaitable[CaptureResult]]
type _TurnStep = eng_mod.TurnOutput | Callable[[_TurnCtx], Awaitable[eng_mod.TurnOutput]]


class _FakeRuntime:
    def __init__(
        self, tmp_path: Path, *, create_wav: bool = True, block_alarm: bool = False,
        watchdog_s: float | None = None,
    ) -> None:
        wav = tmp_path / "alarm.wav"
        if create_wav:
            wav.write_bytes(b"RIFF")
        self.cfg = replace(_CFG, audio=replace(_CFG.audio, alarm_sound_path=str(wav)))
        self.now = 10.0
        self.speak_advance_s = 0.0
        self.is_healthy = True
        self.watchdog_interval_seconds = watchdog_s
        self.stop = asyncio.Event()
        self.lock = asyncio.Lock()
        self._block_alarm = block_alarm
        self._alarm_release = asyncio.Event()
        self._timers: list[TimerEntry] = []
        self.wakes: list[_WakeStep] = []
        self.listens: list[_ListenStep] = []
        self.turns: list[_TurnStep] = []
        self.on_reset: Callable[[], Awaitable[None]] | None = None
        self.speak_error: Exception | None = None
        self.alarm_error: Exception | None = None
        self.speak_from_thread = False
        self.states: list[VoiceState] = []
        self.state_threads: list[int] = []
        self.notifier_events: list[str] = []
        self.watchdog_event = asyncio.Event()
        self.alarm_started = asyncio.Event()
        self.alarm_cancelled = False
        self.alarm_calls: list[tuple[Path, float | None]] = []
        self.fillers: list[tuple[FillerCategory, Tone, bool]] = []
        self.notices: list[tuple[str, Tone, bool]] = []
        self.spoken: list[tuple[Tone, list[str]]] = []
        self.eng_calls: list[tuple[str, Tone, str | None]] = []
        self.reset_calls = 0
        self.speak_cancelled = False
        self.transport = VoiceTransport(
            self.cfg, self, self, self, self, self, self,
            alarm_poll_s=0.001, clock=lambda: self.now, on_state_change=self._record_state,
        )

    async def run(self, *, use_stop: bool = True) -> None:
        coro = self.transport.run(stop_event=self.stop if use_stop else None)
        await asyncio.wait_for(coro, timeout=1.0)

    def _record_state(self, state: VoiceState) -> None:
        self.states.append(state)
        self.state_threads.append(threading.get_ident())

    def fire_timer(self, name: str) -> None:
        self._timers.append(TimerEntry(name=name, total_seconds=5, ends_at=0.0))

    def pop_expired(self) -> list[TimerEntry]:
        expired = self._timers[:]
        self._timers.clear()
        return expired

    def _notify(self, event: str) -> bool:
        self.notifier_events.append(event)
        if event == "watchdog":
            self.watchdog_event.set()
        return True

    def notify_ready(self) -> bool:
        return self._notify("ready")

    def notify_watchdog(self) -> bool:
        return self._notify("watchdog")

    def notify_stopping(self) -> bool:
        return self._notify("stopping")

    async def _record_clip[T](self, target: list[T], item: T) -> bool:
        async with self.lock:
            target.append(item)
        return True

    async def play_filler(
        self, category: FillerCategory, tone: Tone, *,
        gate_capture: bool = True, cancel_event: threading.Event | None = None,
    ) -> bool:
        return await self._record_clip(self.fillers, (category, tone, gate_capture))

    async def play_notice(
        self, message: str, tone: Tone, *,
        gate_capture: bool = True, cancel_event: threading.Event | None = None,
    ) -> bool:
        return await self._record_clip(self.notices, (message, tone, gate_capture))

    async def play_alarm(
        self, path: Path, *,
        max_seconds: float | None = None, cancel_event: threading.Event | None = None,
    ) -> bool:
        self.alarm_calls.append((path, max_seconds))
        self.alarm_started.set()
        if self.alarm_error is not None:
            raise self.alarm_error
        if not self._block_alarm:
            return True
        try:
            await self._alarm_release.wait()
        finally:
            self.alarm_cancelled = cancel_event is not None and cancel_event.is_set()
        return not self.alarm_cancelled

    def cancel_current(self) -> None:
        self._alarm_release.set()

    async def wait_for_wake(
        self, *, cancel_event: asyncio.Event | None = None, drain: bool = False
    ) -> WakeDetection | None:
        if cancel_event is not None and cancel_event.is_set():
            return None
        if not self.wakes:
            self.stop.set()
            return None
        step = self.wakes.pop(0)
        return step if isinstance(step, WakeDetection) else await step(cancel_event)

    async def reset_wake_word(self) -> None:
        self.reset_calls += 1
        if self.on_reset is not None:
            await self.on_reset()

    async def listen_utterance(
        self, *, max_listen_seconds: float, wake_check_seconds: float | None = None,
        on_wake_silence: Callable[[], Awaitable[None]] | None = None,
        follow_up: bool = False, cancel_event: asyncio.Event | None = None,
    ) -> CaptureResult:
        assert cancel_event is not None
        step = self.listens.pop(0)
        if isinstance(step, CaptureResult):
            return step
        return await step(_ListenCtx(follow_up, on_wake_silence, cancel_event))

    async def speak_token_stream(
        self, tokens: AsyncIterator[str], tone: Tone, *, gate_capture: bool = True,
        on_first_write: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        # Hold shared arbitrator lock across token iteration to verify lazy start + flush
        async with self.lock:
            collected: list[str] = []
            try:
                async for tok in tokens:
                    if not collected:
                        if self.speak_error is not None:
                            raise self.speak_error
                        self.now += self.speak_advance_s
                        if on_first_write is not None:
                            if self.speak_from_thread:
                                await asyncio.to_thread(on_first_write)
                            else:
                                on_first_write()
                    collected.append(tok)
            except asyncio.CancelledError:
                self.speak_cancelled = True
                raise
            self.spoken.append((tone, collected))
            return True

    async def handle_text(
        self, text: str, *, session_id: str = "local", tone: Tone = "neutral",
        source: TurnSource = "console", wake_word: str | None = None,
        backend_override: eng_mod.BackendMode = "hybrid", stt_ms: float | None = None,
        on_token: OnTokenCallback | None = None, on_filler: eng_mod.OnFillerCallback | None = None,
        on_notice: eng_mod.OnNoticeCallback | None = None,
        tts_ttfa_fn: Callable[[], float | None] | None = None,
    ) -> eng_mod.TurnOutput:
        assert on_token is not None and on_filler is not None
        assert on_notice is not None and tts_ttfa_fn is not None
        self.eng_calls.append((text, tone, wake_word))
        step = self.turns.pop(0)
        if isinstance(step, eng_mod.TurnOutput):
            if step.text:
                on_token(step.text)
            return step
        return await step(_TurnCtx(tone, on_token, on_filler, on_notice, tts_ttfa_fn))


async def test_validation_and_invalid_watchdog_fails_without_leaking(tmp_path: Path) -> None:
    rt = _FakeRuntime(tmp_path)
    with pytest.raises(ValueError, match="session_id"):
        VoiceTransport(rt.cfg, rt, rt, rt, rt, rt, rt, session_id="  ")
    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="alarm_poll_s"):
            VoiceTransport(rt.cfg, rt, rt, rt, rt, rt, rt, alarm_poll_s=bad)
    rt.watchdog_interval_seconds = 0.0
    before = len(asyncio.all_tasks())
    with pytest.raises(ValueError, match="watchdog_interval_seconds"):
        await rt.run(use_stop=False)
    assert len(asyncio.all_tasks()) == before
    assert rt.notifier_events == []


async def test_one_breath_ttfa_thread_callback_and_offloop_reset(tmp_path: Path) -> None:
    rt = _FakeRuntime(tmp_path)
    rt.speak_from_thread = True
    rt.speak_advance_s = 0.25
    ttfa_seen: list[float | None] = []
    loop_thread = threading.get_ident()

    async def _turn(ctx: _TurnCtx) -> eng_mod.TurnOutput:
        assert rt.reset_calls == 0
        ctx.on_token("It is noon.")
        while ctx.ttfa() is None:
            await asyncio.sleep(0)
        ttfa_seen.append(ctx.ttfa())
        return _out("It is noon.")

    rt.wakes = [_JARVIS]
    rt.listens = [CaptureResult("what time is it", 42.0), CaptureResult("", 5.0, timed_out=True)]
    rt.turns = [_turn]
    await rt.run()
    assert rt.states == [
        VoiceState.WAKE_CHECK, VoiceState.PROCESSING, VoiceState.SPEAKING,
        VoiceState.FOLLOW_UP, VoiceState.STANDBY,
    ]
    assert set(rt.state_threads) == {loop_thread}
    assert rt.fillers == []
    assert rt.reset_calls == 1
    assert rt.spoken == [("neutral", ["It is noon."])]
    assert ttfa_seen == [pytest.approx(250.0)]
    assert rt.notifier_events == ["ready", "stopping"]


async def test_greeting_follow_up_preserves_tone_and_end_chat_skips_follow_up(
    tmp_path: Path,
) -> None:
    rt = _FakeRuntime(tmp_path)

    async def _greet(ctx: _ListenCtx) -> CaptureResult:
        assert ctx.on_silence is not None
        await ctx.on_silence()
        return CaptureResult("first question", 15.0)

    rt.wakes = [_BABE]
    rt.listens = [_greet, CaptureResult("thanks bye", 12.0)]
    rt.turns = [_out("Answer one."), _out("Later.", ended_chat=True)]
    await rt.run()
    assert rt.fillers == [("greetings", "sassy", True)]
    assert rt.eng_calls == [("first question", "sassy", "hey_babe"), ("thanks bye", "sassy", None)]
    assert VoiceState.LISTENING in rt.states
    assert rt.states[-2:] == [VoiceState.SPEAKING, VoiceState.STANDBY]


async def test_multi_round_filler_and_notice_flush_speech_without_deadlock(
    tmp_path: Path,
) -> None:
    rt = _FakeRuntime(tmp_path)

    async def _multi_round(ctx: _TurnCtx) -> eng_mod.TurnOutput:
        await _await_if_needed(ctx.on_filler("tier3", ctx.tone))
        ctx.on_token("   ")
        await _await_if_needed(ctx.on_filler("tier4", ctx.tone))
        ctx.on_token("Let me check.")
        await asyncio.sleep(0)
        await _await_if_needed(ctx.on_filler("tool", ctx.tone))
        await _await_if_needed(ctx.on_notice("Gemini offline."))
        ctx.on_token("All done.")
        return _out("Let me check. All done.", ended_chat=True)

    rt.wakes = [_JARVIS, _JARVIS]
    rt.listens = [CaptureResult("complex query", 20.0), CaptureResult("stop", 5.0)]
    rt.turns = [_multi_round, _out("", ended_chat=True, stopped=True)]
    await rt.run()
    assert rt.fillers == [
        ("tier3_fillers", "neutral", True),
        ("tier4_fillers", "neutral", True),
        ("tool_fillers", "neutral", True),
    ]
    assert rt.notices == [("Gemini offline.", "neutral", True)]
    assert rt.spoken == [("neutral", ["Let me check."]), ("neutral", ["All done."])]


async def test_shutdown_mid_turn_and_speak_error_propagation(tmp_path: Path) -> None:
    rt = _FakeRuntime(tmp_path)
    engine_cancelled = asyncio.Event()

    async def _slow_turn(ctx: _TurnCtx) -> eng_mod.TurnOutput:
        ctx.on_token("Partial")
        await asyncio.sleep(0)
        rt.stop.set()
        return await _hang_until_cancelled(engine_cancelled)

    rt.wakes = [_JARVIS]
    rt.listens = [CaptureResult("hang", 10.0)]
    rt.turns = [_slow_turn]
    await rt.run()
    assert engine_cancelled.is_set()
    assert rt.speak_cancelled
    assert rt.notifier_events == ["ready", "stopping"]

    err_rt = _FakeRuntime(tmp_path)
    err_rt.speak_error = OSError("usb speaker gone")
    blocked_cancelled = asyncio.Event()

    async def _blocked_engine(ctx: _TurnCtx) -> eng_mod.TurnOutput:
        ctx.on_token("Hello")
        return await _hang_until_cancelled(blocked_cancelled)

    err_rt.wakes = [_JARVIS]
    err_rt.listens = [CaptureResult("speak fail", 10.0)]
    err_rt.turns = [_blocked_engine]
    with pytest.raises(OSError, match="usb speaker gone"):
        await err_rt.run(use_stop=False)
    assert blocked_cancelled.is_set()
    assert err_rt.notifier_events == ["ready", "stopping"]


async def test_alarm_preempts_in_flight_reset_and_coalesces_secondary_timer(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rt = _FakeRuntime(tmp_path, block_alarm=True)
    reset_started = asyncio.Event()
    release_reset = asyncio.Event()
    in_reset = 0
    overlapped = False
    resets_before_mute = 0

    async def _slow_reset() -> None:
        nonlocal in_reset, overlapped
        in_reset += 1
        overlapped |= in_reset > 1
        reset_started.set()
        await release_reset.wait()
        in_reset -= 1

    async def _mute_after_reset(_c: asyncio.Event | None) -> WakeDetection | None:
        nonlocal resets_before_mute
        assert in_reset == 0
        resets_before_mute = rt.reset_calls
        rt.fire_timer("sauce")
        return _BABE

    rt.on_reset = _slow_reset
    rt.wakes = [_JARVIS, _mute_after_reset]
    rt.listens = [
        CaptureResult("hi", 5.0), CaptureResult("", 5.0, timed_out=True),
        CaptureResult("what is the weather", 12.0),
    ]
    rt.turns = [_out("Hello."), _out("Sunny.", ended_chat=True)]
    with caplog.at_level(logging.INFO, logger=LOGGER_NAME):
        run_task = asyncio.create_task(rt.run())
        await asyncio.wait_for(reset_started.wait(), timeout=1.0)
        rt.fire_timer("pasta")
        await asyncio.wait_for(rt.alarm_started.wait(), timeout=1.0)
        release_reset.set()
        await run_task
    assert not overlapped
    assert resets_before_mute == 1
    assert rt.alarm_cancelled
    assert len(rt.alarm_calls) == 1
    assert rt.eng_calls[1] == ("what is the weather", "sassy", "hey_babe")
    assert any("Coalesced secondary timer alarms" in r.message for r in caplog.records)


async def test_alarm_missing_wav_shutdown_and_same_tick_error(tmp_path: Path) -> None:
    rt = _FakeRuntime(tmp_path, create_wav=False)

    async def _fire(cancel: asyncio.Event | None) -> WakeDetection | None:
        rt.fire_timer("pasta")
        return await _wait_cancel(cancel)

    rt.wakes = [_fire]
    await rt.run()
    assert rt.alarm_calls == []
    assert rt.notices == [("Timer done: pasta.", "neutral", False)]
    assert voice_mod._resolve_alarm_path("audio/rooster_alarm.wav").is_absolute()

    stop_rt = _FakeRuntime(tmp_path, block_alarm=True)

    async def _stop_on_alarm(_c: asyncio.Event | None) -> WakeDetection | None:
        await stop_rt.alarm_started.wait()
        stop_rt.stop.set()
        return None

    stop_rt.fire_timer("cake")
    stop_rt.wakes = [_stop_on_alarm]
    await stop_rt.run()
    assert stop_rt.alarm_cancelled

    err_rt = _FakeRuntime(tmp_path)
    err_rt.alarm_error = OSError("alarm audio device lost")
    err_rt.fire_timer("tea")
    err_rt.wakes = [_JARVIS]
    with pytest.raises(OSError, match="alarm audio device lost"):
        await err_rt.run(use_stop=False)


async def test_alarm_interrupts_follow_up_and_watchdog_lifecycle(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    rt = _FakeRuntime(tmp_path, block_alarm=False)

    async def _fire_in_follow_up(ctx: _ListenCtx) -> CaptureResult:
        rt.fire_timer("tea")
        await ctx.cancel.wait()
        return CaptureResult("", 5.0, interrupted=True)

    rt.wakes = [_JARVIS]
    rt.listens = [CaptureResult("hello", 5.0), _fire_in_follow_up]
    rt.turns = [_out("Hi.")]
    await rt.run()
    assert rt.states == [
        VoiceState.WAKE_CHECK, VoiceState.PROCESSING, VoiceState.SPEAKING,
        VoiceState.FOLLOW_UP, VoiceState.ALARM_RINGING, VoiceState.STANDBY,
    ]

    wd = _FakeRuntime(tmp_path, watchdog_s=0.002)
    wd.wakes = [_wait_cancel]
    with caplog.at_level(logging.ERROR, logger=LOGGER_NAME):
        task = asyncio.create_task(wd.run(use_stop=False))
        await asyncio.wait_for(wd.watchdog_event.wait(), timeout=1.0)
        wd.is_healthy = False
        await task
    assert wd.notifier_events[0] == "ready"
    assert "watchdog" in wd.notifier_events
    assert wd.notifier_events[-1] == "stopping"
    assert any("health check failed" in rec.message for rec in caplog.records)
