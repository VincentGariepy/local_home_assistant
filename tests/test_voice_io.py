from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
import pytest
from numpy.typing import NDArray

from audio.device import AudioDevice, CaptureConsumer
from audio.output import AudioOutputArbitrator
from audio.stt import MoonshineSTT, TranscriptErrorEvent, TranscriptEvent, TranscriptLine
from audio.wake_word import WakeDetection, WakeWordDetector
from core.config import Tone, load_config
from transports import voice_io as vio_mod

_CFG = load_config()
type _EventListener = Callable[[TranscriptEvent | TranscriptErrorEvent], None]


def _check_protocols(
    dev: AudioDevice, arb: AudioOutputArbitrator, wake: WakeWordDetector, stt: MoonshineSTT
) -> tuple[
    vio_mod.CaptureDeviceProtocol, vio_mod.OutputArbitratorProtocol,
    vio_mod.WakeDetectorProtocol, vio_mod.STTProviderProtocol,
]:
    return dev, arb, wake, stt


@dataclass
class _FakeLine:
    text: str
    start_time: float = 0.0
    duration: float = 0.6
    audio_data: Sequence[float] | None = None


@dataclass
class _LineEvent:
    line: TranscriptLine | None = None


class LineStarted(_LineEvent): ...


class LineTextChanged(_LineEvent): ...


class LineCompleted(_LineEvent): ...


@dataclass
class Error:
    error: object


def _done(text: str, duration: float = 0.6, rms: float = 0.1) -> LineCompleted:
    return LineCompleted(_FakeLine(text, 0.0, duration, [rms] * 160))


async def _launch[T](coro: Coroutine[object, object, T]) -> asyncio.Task[T]:
    task = asyncio.create_task(coro)
    await asyncio.sleep(0)
    return task


class _FakeDevice:
    def __init__(self) -> None:
        self.is_healthy = True
        self.consumer: CaptureConsumer | None = None
        self.history: list[tuple[bool, bool, bool]] = []

    def set_capture_consumer(
        self, consumer: CaptureConsumer | None, *,
        drain: bool = True, replay_pre_trigger: bool = False,
    ) -> None:
        self.consumer = consumer
        self.history.append((consumer is not None, drain, replay_pre_trigger))

    def push_frame(self) -> None:
        if self.consumer is not None:
            self.consumer(np.zeros(1280, dtype=np.int16))


class _FakeArbitrator:
    def __init__(self, *, block_before_iter: bool = False) -> None:
        self._block_before_iter = block_before_iter
        self.blocked = asyncio.Event()
        self.stream_calls: list[tuple[int, bool, int]] = []

    async def play_async_f32_stream(
        self, chunks: AsyncIterator[NDArray[np.float32]], src_rate: int, *,
        gate_capture: bool = True, on_first_write: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        if self._block_before_iter:
            self.blocked.set()
            await asyncio.Event().wait()
        count = 0
        async for chunk in chunks:
            if count == 0 and on_first_write is not None:
                on_first_write()
            if chunk.size > 0:
                count += 1
        self.stream_calls.append((src_rate, gate_capture, count))
        return True


class _FakeTTS:
    def __init__(self) -> None:
        self.sample_rate = 24000
        self.calls: list[tuple[str, Tone]] = []

    def synthesize(
        self, text: str, tone: Tone, on_chunk: Callable[[NDArray[np.float32]], None] | None = None
    ) -> NDArray[np.float32]:
        self.calls.append((text, tone))
        arr = np.full(64, 0.25, dtype=np.float32)
        if on_chunk is not None:
            on_chunk(arr)
        return arr

    def warmup(self, text: str = "Ready.") -> None: ...


class _FakeWake:
    def __init__(
        self, hits: Sequence[WakeDetection | None] = (), *, error: Exception | None = None
    ) -> None:
        self._hits = list(hits)
        self._error = error
        self.detect_calls = 0
        self.reset_threads: list[int] = []

    def detect(self, pcm_s16: NDArray[np.int16]) -> WakeDetection | None:
        self.detect_calls += 1
        if self._error is not None:
            raise self._error
        return self._hits.pop(0) if self._hits else None

    def reset(self) -> None:
        self.reset_threads.append(threading.get_ident())


class _FakeStream:
    def __init__(
        self, *, on_start: Callable[[], None] | None = None,
        on_stop: Callable[[_FakeStream], None] | None = None, add_delay_s: float = 0.0,
    ) -> None:
        self._listener: _EventListener | None = None
        self._on_start = on_start
        self._on_stop = on_stop
        self._add_delay_s = add_delay_s
        self.stop_calls = 0
        self.exited = False
        self.add_after_stop = False
        self.overlap_detected = False
        self.audio_calls = 0
        self._in_native = 0
        self._guard = threading.Lock()

    @contextmanager
    def _native(self) -> Iterator[None]:
        with self._guard:
            self.overlap_detected |= self._in_native > 0
            self._in_native += 1
        try:
            yield
        finally:
            with self._guard:
                self._in_native -= 1

    def __enter__(self) -> _FakeStream:
        return self

    def __exit__(self, *_args: object) -> None:
        self.exited = True

    def add_listener(self, listener: _EventListener) -> None:
        self._listener = listener

    def start(self) -> None:
        if self._on_start is not None:
            self._on_start()

    def add_audio(self, audio_data: list[float], sample_rate: int = 16000) -> None:
        with self._native():
            self.add_after_stop |= self.stop_calls > 0 or self.exited
            self.audio_calls += 1
            if self._add_delay_s > 0.0:
                time.sleep(self._add_delay_s)

    def stop(self) -> object:
        with self._native():
            self.stop_calls += 1
            if self._on_stop is not None:
                self._on_stop(self)
        return None

    def emit(self, event: TranscriptEvent | TranscriptErrorEvent) -> None:
        assert self._listener is not None
        self._listener(event)


class _FakeSTT:
    def __init__(self, streams: Sequence[_FakeStream]) -> None:
        self._streams = list(streams)
        self.created: list[_FakeStream] = []

    def create_stream(self) -> _FakeStream:
        stream = self._streams.pop(0)
        self.created.append(stream)
        return stream


class _TrackedTokens:
    def __init__(self, items: Sequence[str]) -> None:
        self._items = list(items)
        self.closed = False

    def __aiter__(self) -> _TrackedTokens:
        return self

    async def __anext__(self) -> str:
        if not self._items:
            raise StopAsyncIteration
        return self._items.pop(0)

    async def aclose(self) -> None:
        self.closed = True


class _Env:
    def __init__(
        self, *, streams: Sequence[_FakeStream] = (), wake: _FakeWake | None = None,
        arb: _FakeArbitrator | None = None, now: float = 10.0,
    ) -> None:
        self.now = now
        self.dev = _FakeDevice()
        self.arb = _FakeArbitrator() if arb is None else arb
        self.wake = _FakeWake() if wake is None else wake
        self.stt = _FakeSTT(streams)
        self.tts = _FakeTTS()
        self.vio = vio_mod.VoiceIO(
            _CFG, self.dev, self.arb, self.wake, self.stt, self.tts, clock=lambda: self.now
        )

    async def start_listen(
        self, max_s: float = 5.0, *, wake_s: float | None = None,
        on_silence: Callable[[], Awaitable[None]] | None = None,
        follow_up: bool = False, cancel: asyncio.Event | None = None,
    ) -> asyncio.Task[vio_mod.CaptureResult]:
        return await _launch(self.vio.listen_utterance(
            max_listen_seconds=max_s, wake_check_seconds=wake_s,
            on_wake_silence=on_silence, follow_up=follow_up, cancel_event=cancel,
        ))


async def test_wait_for_wake_single_hit_detach_and_reset() -> None:
    entry = _CFG.wake_words.entries[0]
    hit = WakeDetection(entry=entry, score=0.91)
    env = _Env(wake=_FakeWake([None, hit, WakeDetection(entry=entry, score=0.99)]))
    assert env.vio.is_healthy

    task = await _launch(env.vio.wait_for_wake(drain=True))
    assert env.dev.history == [(True, True, False)]
    for _ in range(3):
        env.dev.push_frame()
    assert await task == hit
    assert env.dev.consumer is None
    assert env.dev.history[-1] == (False, False, False)
    assert env.wake.detect_calls == 2
    assert env.wake.reset_threads == []

    await env.vio.reset_wake_word()
    assert len(env.wake.reset_threads) == 1
    assert env.wake.reset_threads[0] != threading.get_ident()


async def test_wait_for_wake_cancel_and_error_cleanup() -> None:
    env = _Env()
    cancel = asyncio.Event()
    c_task = await _launch(env.vio.wait_for_wake(cancel_event=cancel))
    cancel.set()
    assert await c_task is None
    assert env.dev.consumer is None

    err_env = _Env(wake=_FakeWake(error=RuntimeError("oww failed")))
    e_task = await _launch(err_env.vio.wait_for_wake())
    err_env.dev.push_frame()
    with pytest.raises(RuntimeError, match="oww failed"):
        await e_task
    assert err_env.dev.consumer is None

    race_cancel = asyncio.Event()
    r_task = await _launch(err_env.vio.wait_for_wake(cancel_event=race_cancel))
    err_env.dev.push_frame()
    race_cancel.set()
    assert await r_task is None
    assert err_env.dev.consumer is None


async def test_listen_one_breath_keeps_stream_strips_residue_and_joins_flushed_tail() -> None:
    stream = _FakeStream(on_stop=lambda s: s.emit(_done("in Montreal", duration=0.4)))
    env = _Env(streams=[stream])
    greet_calls: list[int] = []

    async def _greet() -> None:
        greet_calls.append(1)

    task = await env.start_listen(wake_s=0.05, on_silence=_greet)
    assert env.dev.history[0] == (True, False, True)
    stream.emit(LineStarted())
    await asyncio.sleep(0)
    env.now += 0.1
    stream.emit(LineStarted())
    await asyncio.sleep(0)
    assert stream.stop_calls == 0

    stream.emit(_done("Hey Jarvis, what is the weather", duration=0.8))
    res = await task
    assert greet_calls == []
    assert res == vio_mod.CaptureResult(text="what is the weather in Montreal", stt_ms=res.stt_ms)
    assert env.dev.consumer is None
    assert stream.stop_calls == 1
    assert stream.exited


async def test_listen_bare_wake_residue_triggers_greeting_and_fresh_stream() -> None:
    second_ready = asyncio.Event()
    first = _FakeStream()
    second = _FakeStream(on_start=second_ready.set)
    env = _Env(streams=[first, second])
    greeted = asyncio.Event()

    async def _greet() -> None:
        assert first.stop_calls == 1
        assert first.exited
        assert env.dev.consumer is None
        greeted.set()

    task = await env.start_listen(wake_s=0.01, on_silence=_greet)
    first.emit(LineStarted())
    first.emit(_done("Hey Jarvis", duration=0.3))
    await asyncio.sleep(0)
    env.now += 0.05
    await asyncio.wait_for(second_ready.wait(), timeout=1.0)
    assert greeted.is_set()
    assert env.dev.history[-1] == (True, True, False)

    second.emit(_done("Turn on the lamp", duration=0.7))
    res = await task
    assert res == vio_mod.CaptureResult(text="Turn on the lamp", stt_ms=res.stt_ms)
    assert second.stop_calls == 1
    assert second.exited


async def test_listen_wake_check_without_callback_times_out_and_validates_args() -> None:
    stream = _FakeStream()
    env = _Env(streams=[stream])

    async def _noop() -> None: ...

    with pytest.raises(ValueError, match="on_wake_silence requires wake_check_seconds"):
        await env.vio.listen_utterance(max_listen_seconds=5.0, on_wake_silence=_noop)

    task = await env.start_listen(wake_s=0.02)
    env.now += 0.05
    stream.emit(_done("Hey Jarvis", duration=0.2))
    res = await task
    assert res == vio_mod.CaptureResult(text="", stt_ms=res.stt_ms, timed_out=True)
    assert len(env.stt.created) == 1
    assert env.dev.consumer is None


async def test_listen_cancel_during_on_wake_silence() -> None:
    env = _Env(streams=[_FakeStream()])
    greet_started = asyncio.Event()
    greet_cancelled = asyncio.Event()
    cancel = asyncio.Event()

    async def _slow_greet() -> None:
        greet_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            greet_cancelled.set()

    task = await env.start_listen(wake_s=0.01, on_silence=_slow_greet, cancel=cancel)
    env.now += 0.05
    await asyncio.wait_for(greet_started.wait(), timeout=1.0)
    cancel.set()

    res = await task
    assert greet_cancelled.is_set()
    assert res == vio_mod.CaptureResult(text="", stt_ms=res.stt_ms, interrupted=True)
    assert len(env.stt.created) == 1
    assert env.dev.consumer is None


async def test_listen_max_utterance_cap_with_zero_clock_and_cleared_latest_text() -> None:
    capped = _FakeStream()
    stale = _FakeStream()
    env = _Env(streams=[capped, stale], now=0.0)

    t1 = await env.start_listen(30.0)
    capped.emit(LineStarted())
    await asyncio.sleep(0)
    env.now += 15.5
    capped.emit(LineTextChanged(_FakeLine("Hey Jarvis, long rambling", 0.0, 15.0)))
    capped.emit(LineStarted())
    r1 = await t1
    assert r1 == vio_mod.CaptureResult(text="long rambling", stt_ms=r1.stt_ms)
    assert capped.stop_calls == 1
    assert env.dev.consumer is None

    env.now = 0.0
    t2 = await env.start_listen(30.0)
    stale.emit(LineStarted())
    stale.emit(_done("Hey Jarvis", duration=0.4))
    stale.emit(LineStarted())
    await asyncio.sleep(0)
    env.now += 15.5
    stale.emit(LineStarted())
    r2 = await t2
    assert r2 == vio_mod.CaptureResult(text="", stt_ms=r2.stt_ms, timed_out=True)


async def test_listen_follow_up_strips_wake_residue_filters_noise_and_times_out() -> None:
    accept_stream = _FakeStream()
    timeout_stream = _FakeStream()
    env = _Env(streams=[accept_stream, timeout_stream])

    t1 = await env.start_listen(follow_up=True)
    accept_stream.emit(_done("uh", duration=0.5, rms=0.1))
    accept_stream.emit(_done("quiet speech", duration=0.8, rms=0.002))
    accept_stream.emit(_done("Hey Jarvis", duration=0.8, rms=0.1))
    accept_stream.emit(_done("Hey Jarvis, stop", duration=0.2, rms=0.08))
    r1 = await t1
    assert r1 == vio_mod.CaptureResult(text="stop", stt_ms=r1.stt_ms)

    t2 = await env.start_listen(0.05, follow_up=True)
    env.now += 0.1
    timeout_stream.emit(_done("hmm", duration=0.6, rms=0.1))
    r2 = await t2
    assert r2 == vio_mod.CaptureResult(text="", stt_ms=r2.stt_ms, timed_out=True)


async def test_listen_error_preservation_cancel_during_close_and_thread_safety() -> None:
    loop = asyncio.get_running_loop()
    cancel_close = asyncio.Event()

    def _fail_stop(_stream: _FakeStream) -> None:
        raise RuntimeError("secondary stop error")

    def _cancel_on_stop(_stream: _FakeStream) -> None:
        loop.call_soon_threadsafe(cancel_close.set)

    err_s = _FakeStream(on_stop=_fail_stop)
    can_s = _FakeStream(on_stop=_cancel_on_stop)
    race_s = _FakeStream(add_delay_s=0.002)
    env = _Env(streams=[err_s, can_s, race_s])

    t_err = await env.start_listen()
    err_s.emit(Error(RuntimeError("primary stt crash")))
    with pytest.raises(RuntimeError, match="primary stt crash"):
        await t_err
    assert err_s.stop_calls == 1
    assert err_s.exited
    assert env.dev.consumer is None

    t_can = await env.start_listen(cancel=cancel_close)
    can_s.emit(_done("what time is it", duration=0.6))
    r_can = await t_can
    assert r_can == vio_mod.CaptureResult(text="", stt_ms=r_can.stt_ms, interrupted=True)
    assert can_s.stop_calls == 1
    assert can_s.exited

    race_cancel = asyncio.Event()
    stop_feeder = threading.Event()
    enough = threading.Event()

    def _feed() -> None:
        while not stop_feeder.is_set():
            env.dev.push_frame()
            if race_s.audio_calls >= 5:
                enough.set()

    t_race = await env.start_listen(cancel=race_cancel)
    feeder = threading.Thread(target=_feed, daemon=True)
    feeder.start()
    try:
        assert await asyncio.to_thread(enough.wait, 2.0)
        race_cancel.set()
        assert (await t_race).interrupted
    finally:
        stop_feeder.set()
        feeder.join(timeout=2.0)

    assert race_s.stop_calls == 1
    assert race_s.exited
    assert not race_s.overlap_detected
    assert not race_s.add_after_stop


async def test_speak_token_stream_and_pre_iteration_cancel_closes_tokens() -> None:
    env = _Env()
    first_writes: list[int] = []

    ok = await env.vio.speak_token_stream(
        _TrackedTokens(["Hello there. ", "How are you?"]), "neutral", gate_capture=False,
        on_first_write=lambda: first_writes.append(1),
    )
    assert ok
    assert len(first_writes) == 1
    assert env.arb.stream_calls[-1] == (24000, False, 2)
    assert [text for text, _ in env.tts.calls] == ["Hello there.", "How are you?"]

    pre_tokens = _TrackedTokens(["Never spoken."])
    pre_cancel = threading.Event()
    pre_cancel.set()
    assert not await env.vio.speak_token_stream(pre_tokens, "sassy", cancel_event=pre_cancel)
    assert pre_tokens.closed

    blocking_arb = _FakeArbitrator(block_before_iter=True)
    blocked_env = _Env(arb=blocking_arb)
    blocked_tokens = _TrackedTokens(["Waiting on arbitrator lock."])
    speak_task = asyncio.create_task(blocked_env.vio.speak_token_stream(blocked_tokens, "neutral"))
    await asyncio.wait_for(blocking_arb.blocked.wait(), timeout=1.0)
    speak_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await speak_task
    assert blocked_tokens.closed
