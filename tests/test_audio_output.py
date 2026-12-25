from __future__ import annotations

import asyncio
import concurrent.futures
import math
import threading
from collections.abc import (
    AsyncGenerator,
    Callable,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from audio.device import AudioDevice
from audio.output import _BRIDGE_QUEUE_MAXSIZE, AudioOutputArbitrator
from audio.pcm import AudioStream, write_wav_mono_s16
from core.config import AudioConfig


def _make_cfg(*, drain_ms: int = 80, alarm_max_s: float = 0.24) -> AudioConfig:
    return AudioConfig(
        device_name_match="ReSpeaker Lite",
        sample_rate=16000,
        channels=2,
        capture_channel=0,
        chunk_samples=1280,
        drain_silence_ms=drain_ms,
        follow_up_seconds=15.0,
        wake_speech_check_seconds=0.55,
        pre_trigger_buffer_ms=0,
        alarm_max_seconds=alarm_max_s,
        alarm_sound_path="audio/rooster_alarm.wav",
        fillers_dir="audio/fillers",
    )


def _tone(samples: int = 1280, val: float = 0.25) -> NDArray[np.float32]:
    return np.full(samples, val, dtype=np.float32)


def _cancel_from_thread(arb: AudioOutputArbitrator) -> None:
    thread = threading.Thread(target=arb.cancel_current)
    thread.start()
    thread.join(timeout=2.0)
    assert not thread.is_alive()


def _blocking_first_chunk(
    loop: asyncio.AbstractEventLoop,
    *,
    before: Callable[[], None] | None = None,
    after: Callable[[], None] | None = None,
) -> tuple[Callable[[bytes], None], asyncio.Event, threading.Event]:
    entered, release, hit = asyncio.Event(), threading.Event(), False

    def on_chunk(_: bytes) -> None:
        nonlocal hit
        if hit:
            return
        hit = True
        if before is not None:
            before()
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(timeout=2.0)
        if after is not None:
            after()

    return on_chunk, entered, release


class _FakePlaybackDevice:
    def __init__(
        self,
        cfg: AudioConfig | None = None,
        *,
        on_chunk: Callable[[bytes], None] | None = None,
        on_cancel: Callable[[], None] | None = None,
    ) -> None:
        self._cfg = _make_cfg() if cfg is None else cfg
        self.on_chunk = on_chunk
        self.on_cancel = on_cancel
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self.writes: list[bytes] = []
        self.timeline: list[str] = []
        self.cancel_calls = 0

    @property
    def config(self) -> AudioConfig:
        return self._cfg

    @property
    def gate_events(self) -> list[bool]:
        return [e == "gate:True" for e in self.timeline if e.startswith("gate:")]

    def set_capture_gated(self, gated: bool) -> None:
        self.timeline.append(f"gate:{gated}")

    def cancel_playback(self) -> None:
        with self._lock:
            self.cancel_calls += 1
            self._cancel.set()
            self._cancel = threading.Event()
        if self.on_cancel is not None:
            self.on_cancel()

    def submit_playback(
        self,
        chunks: Iterable[bytes],
        *,
        on_first_write: Callable[[], None] | None = None,
        cancel_events: Sequence[threading.Event] = (),
    ) -> concurrent.futures.Future[bool]:
        with self._lock:
            events = (self._cancel, *cancel_events)
        future: concurrent.futures.Future[bool] = concurrent.futures.Future()

        def _worker() -> None:
            wrote_any = False
            it = iter(chunks)
            try:
                for chunk in it:
                    if any(ev.is_set() for ev in events):
                        future.set_result(False)
                        return
                    if not chunk:
                        continue
                    if not wrote_any:
                        wrote_any = True
                        if on_first_write is not None:
                            on_first_write()
                    if self.on_chunk is not None:
                        self.on_chunk(chunk)
                    self.writes.append(chunk)
                future.set_result(not any(ev.is_set() for ev in events))
            except Exception as exc:
                future.set_exception(exc)
            finally:
                if isinstance(it, Generator):
                    it.close()

        threading.Thread(target=_worker, daemon=True).start()
        return future


async def test_sync_stream_serialization_gating_and_rate_validation() -> None:
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=0))
    dev.on_chunk, first_started, release_first = _blocking_first_chunk(
        asyncio.get_running_loop(), before=lambda: dev.timeline.append("t1_write")
    )
    arb = AudioOutputArbitrator(dev)

    with pytest.raises(ValueError, match="src_rate"):
        await arb.play_f32_stream([_tone()], 0)

    t1 = asyncio.create_task(arb.play_f32_stream([_tone()], 16000))
    await first_started.wait()
    t2 = asyncio.create_task(
        arb.play_f32_stream(
            [_tone()], 16000, on_first_write=lambda: dev.timeline.append("t2_write")
        )
    )
    await asyncio.sleep(0)
    release_first.set()
    r1, r2 = await asyncio.gather(t1, t2)
    assert (r1, r2) == (True, True)
    expected = ["gate:True", "t1_write", "gate:False", "gate:True", "t2_write", "gate:False"]
    assert dev.timeline == expected

    dev.timeline.clear()
    assert await arb.play_f32_stream([_tone()], 16000, gate_capture=False) is True
    assert dev.gate_events == []


async def test_empty_sync_and_async_streams_skip_drain_and_first_write() -> None:
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=80))
    arb = AudioOutputArbitrator(dev)
    first_writes: list[int] = []
    closed: list[bool] = []

    def mark() -> None:
        first_writes.append(1)

    async def empty_async() -> AsyncGenerator[NDArray[np.float32], None]:
        try:
            for _ in range(0):
                yield _tone()
        finally:
            closed.append(True)

    assert await arb.play_f32_stream([], 16000, on_first_write=mark) is True
    assert await arb.play_f32_stream([_tone(0)], 16000, on_first_write=mark) is True
    assert await arb.play_async_f32_stream(empty_async(), 16000, on_first_write=mark) is True
    assert closed == [True] and dev.writes == [] and first_writes == []


async def test_idle_cancel_and_precancelled_queued_session_skip_gating() -> None:
    on_chunk, first_started, release_first = _blocking_first_chunk(asyncio.get_running_loop())
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=0), on_chunk=on_chunk)
    arb = AudioOutputArbitrator(dev)

    _cancel_from_thread(arb)
    assert dev.cancel_calls == 0

    t1 = asyncio.create_task(arb.play_f32_stream([_tone()], 16000))
    await first_started.wait()
    queued_cancel = threading.Event()
    t2 = asyncio.create_task(arb.play_f32_stream([_tone()], 16000, cancel_event=queued_cancel))
    await asyncio.sleep(0)
    queued_cancel.set()
    release_first.set()

    r1, r2 = await asyncio.gather(t1, t2)
    assert (r1, r2) == (True, False)
    assert dev.gate_events == [True, False] and len(dev.writes) == 1


async def test_cancel_current_before_first_write_skips_drain_and_callback() -> None:
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=80))
    arb = AudioOutputArbitrator(dev)
    first_writes: list[int] = []
    gen_closed: list[bool] = []

    def chunks() -> Iterator[NDArray[np.float32]]:
        try:
            _cancel_from_thread(arb)
            yield _tone()
        finally:
            gen_closed.append(True)

    ok = await arb.play_f32_stream(chunks(), 16000, on_first_write=lambda: first_writes.append(1))
    assert ok is False and gen_closed == [True]
    assert dev.writes == [] and first_writes == [] and dev.gate_events == [True, False]


async def test_async_stream_resampling_backpressure_and_completion() -> None:
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=80))
    arb = AudioOutputArbitrator(dev)
    first_writes: list[int] = []
    closed: list[bool] = []

    async def source() -> AsyncGenerator[NDArray[np.float32], None]:
        try:
            for _ in range(12):
                yield _tone(samples=2400)
        finally:
            closed.append(True)

    ok = await arb.play_async_f32_stream(
        source(), 24000, on_first_write=lambda: first_writes.append(1)
    )
    assert ok is True and closed == [True] and first_writes == [1]
    assert dev.writes[-1] == bytes(1280 * 4)
    assert sum(len(b) for b in dev.writes[:-1]) // 4 == 19200
    assert dev.gate_events == [True, False]


async def test_async_stream_cancel_while_bridge_queue_full_closes_generator() -> None:
    on_chunk, first_in_write, release_write = _blocking_first_chunk(asyncio.get_running_loop())
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=80), on_chunk=on_chunk)
    arb = AudioOutputArbitrator(dev)
    tenth_yielded = asyncio.Event()
    produced = 0
    closed: list[bool] = []

    async def fast_source() -> AsyncGenerator[NDArray[np.float32], None]:
        nonlocal produced
        try:
            for idx in range(25):
                produced += 1
                if idx == _BRIDGE_QUEUE_MAXSIZE + 1:
                    tenth_yielded.set()
                yield _tone()
        finally:
            closed.append(True)

    task = asyncio.create_task(arb.play_async_f32_stream(fast_source(), 16000))
    await first_in_write.wait()
    await tenth_yielded.wait()
    for _ in range(5):
        await asyncio.sleep(0)
    assert produced == _BRIDGE_QUEUE_MAXSIZE + 2

    _cancel_from_thread(arb)
    release_write.set()
    assert await task is False and closed == [True]
    assert produced == _BRIDGE_QUEUE_MAXSIZE + 2 and len(dev.writes) == 1
    assert dev.gate_events == [True, False]


async def test_async_stream_cancel_while_awaiting_next_chunk_closes_generator() -> None:
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=80))
    arb = AudioOutputArbitrator(dev)
    waiting_in_anext = asyncio.Event()
    closed: list[bool] = []

    async def slow_source() -> AsyncGenerator[NDArray[np.float32], None]:
        try:
            waiting_in_anext.set()
            await asyncio.Event().wait()
            yield _tone()
        finally:
            closed.append(True)

    task = asyncio.create_task(arb.play_async_f32_stream(slow_source(), 16000))
    await waiting_in_anext.wait()
    _cancel_from_thread(arb)
    assert await task is False and closed == [True]
    assert dev.writes == [] and dev.gate_events == [True, False]


async def test_async_stream_producer_error_and_invalid_rate_close_source() -> None:
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=80))
    arb = AudioOutputArbitrator(dev)
    first_writes: list[int] = []
    closed: list[bool] = []

    async def failing_source(should_fail: bool = True) -> AsyncGenerator[NDArray[np.float32], None]:
        try:
            if should_fail:
                raise RuntimeError("tts upstream failed")
            yield _tone()
        finally:
            closed.append(True)

    with pytest.raises(RuntimeError, match="tts upstream failed"):
        await arb.play_async_f32_stream(
            failing_source(), 16000, on_first_write=lambda: first_writes.append(1)
        )
    assert dev.writes == [] and first_writes == [] and dev.gate_events == [True, False]

    class _TrackedAsyncSource:
        closed = False

        def __aiter__(self) -> _TrackedAsyncSource:
            return self

        async def __anext__(self) -> NDArray[np.float32]:
            raise StopAsyncIteration

        async def aclose(self) -> None:
            self.closed = True

    tracked = _TrackedAsyncSource()
    with pytest.raises(ValueError, match="src_rate"):
        await arb.play_async_f32_stream(tracked, 0)
    assert tracked.closed is True and closed == [True]


@pytest.mark.parametrize("use_async", [False, True])
async def test_task_cancel_waits_for_playback_thread_before_ungating(use_async: bool) -> None:
    loop = asyncio.get_running_loop()
    cancel_observed = asyncio.Event()
    closed: list[bool] = []

    def on_cancel() -> None:
        loop.call_soon_threadsafe(cancel_observed.set)

    dev = _FakePlaybackDevice(_make_cfg(drain_ms=80), on_cancel=on_cancel)
    dev.on_chunk, write_started, release_write = _blocking_first_chunk(
        loop,
        before=lambda: dev.timeline.append("write_start"),
        after=lambda: dev.timeline.append("write_end"),
    )
    arb = AudioOutputArbitrator(dev)

    async def blocking_source() -> AsyncGenerator[NDArray[np.float32], None]:
        try:
            yield _tone()
            await asyncio.Event().wait()
        finally:
            closed.append(True)

    coro = (
        arb.play_async_f32_stream(blocking_source(), 16000)
        if use_async
        else arb.play_f32_stream([_tone()], 16000)
    )
    task = asyncio.create_task(coro)
    await write_started.wait()
    task.cancel()
    await cancel_observed.wait()
    task.cancel()
    assert dev.timeline == ["gate:True", "write_start"]

    release_write.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert bool(closed) is use_async
    assert dev.timeline == ["gate:True", "write_start", "write_end", "gate:False"]


async def test_double_task_cancel_while_async_generator_awaits_in_finally() -> None:
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=0))
    arb = AudioOutputArbitrator(dev)
    in_anext, cleanup_started, allow_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()
    cleaned: list[bool] = []

    async def async_cleanup_source() -> AsyncGenerator[NDArray[np.float32], None]:
        try:
            in_anext.set()
            await asyncio.Event().wait()
            yield _tone()
        finally:
            cleanup_started.set()
            await allow_cleanup.wait()
            cleaned.append(True)

    task = asyncio.create_task(arb.play_async_f32_stream(async_cleanup_source(), 16000))
    await in_anext.wait()
    task.cancel()
    await cleanup_started.wait()
    task.cancel()
    await asyncio.sleep(0)
    assert cleaned == []

    allow_cleanup.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cleaned == [True] and dev.gate_events == [True, False]


async def test_play_wav_chunks_80ms_and_cancels_responsively(tmp_path: Path) -> None:
    wav_path = tmp_path / "chime.wav"
    write_wav_mono_s16(wav_path, _tone(samples=1280 * 5), 16000)

    cancel_ev = threading.Event()
    dev = _FakePlaybackDevice(_make_cfg(drain_ms=80), on_chunk=lambda _: cancel_ev.set())
    assert await AudioOutputArbitrator(dev).play_wav(wav_path, cancel_event=cancel_ev) is False
    assert [len(w) for w in dev.writes] == [1280 * 4]

    full_dev = _FakePlaybackDevice(_make_cfg(drain_ms=0))
    assert await AudioOutputArbitrator(full_dev).play_wav(wav_path) is True
    assert [len(w) for w in full_dev.writes] == [1280 * 4] * 5


async def test_play_alarm_validation_bounds_ungated_and_cancels(tmp_path: Path) -> None:
    wav_path = tmp_path / "alarm.wav"
    empty_path = tmp_path / "empty.wav"
    write_wav_mono_s16(wav_path, _tone(samples=1280 * 2), 16000)
    write_wav_mono_s16(empty_path, _tone(0), 16000)

    now = [0.0]

    def advance_clock(_: bytes) -> None:
        now[0] += 0.08

    dev = _FakePlaybackDevice(_make_cfg(drain_ms=0, alarm_max_s=0.24), on_chunk=advance_clock)
    arb = AudioOutputArbitrator(dev, clock=lambda: now[0])

    for bad in (0.0, -1.0, math.nan, math.inf, cast(float, True)):
        with pytest.raises(ValueError, match="max_seconds"):
            await arb.play_alarm(wav_path, max_seconds=bad)
    with pytest.raises(ValueError, match="no audio samples"):
        await arb.play_alarm(empty_path)

    assert await arb.play_alarm(wav_path) is True
    assert dev.gate_events == [] and len(dev.writes) == 3

    # Default time.monotonic clock + fractional max_seconds truncates to exact sample budget
    budget_dev = _FakePlaybackDevice(_make_cfg(drain_ms=0))
    assert await AudioOutputArbitrator(budget_dev).play_alarm(wav_path, max_seconds=0.10) is True
    assert budget_dev.gate_events == [] and sum(len(w) for w in budget_dev.writes) // 4 == 1600

    cancel_dev = _FakePlaybackDevice(_make_cfg(drain_ms=0))
    cancel_arb = AudioOutputArbitrator(cancel_dev, clock=lambda: 0.0)
    cancel_dev.on_chunk = lambda _: cancel_arb.cancel_current()
    assert await cancel_arb.play_alarm(wav_path, max_seconds=5.0) is False
    assert cancel_dev.gate_events == [] and len(cancel_dev.writes) == 1


class _MiniStream:
    def __init__(self, on_write: Callable[[bytes], None] | None = None) -> None:
        self._on_write = on_write
        self._closed = threading.Event()
        self.writes: list[bytes] = []

    def read(self, num_frames: int, exception_on_overflow: bool = True) -> bytes:
        self._closed.wait(timeout=0.05)
        return b""

    def write(self, frames: bytes) -> None:
        if self._on_write is not None:
            self._on_write(frames)
        self.writes.append(frames)

    def get_read_available(self) -> int:
        return 0

    def start_stream(self) -> None:
        pass

    def stop_stream(self) -> None:
        self._closed.set()

    def close(self) -> None:
        self._closed.set()


class _MiniHost:
    def __init__(self, on_write: Callable[[bytes], None]) -> None:
        self.out_stream = _MiniStream(on_write)

    def get_device_count(self) -> int:
        return 1

    def get_device_info_by_index(self, device_index: int) -> Mapping[str, object]:
        return {"name": "ReSpeaker Lite", "maxInputChannels": 2, "maxOutputChannels": 2}

    def open(
        self,
        *,
        format: int,
        channels: int,
        rate: int,
        input: bool = False,
        output: bool = False,
        input_device_index: int | None = None,
        output_device_index: int | None = None,
        frames_per_buffer: int = 1024,
    ) -> AudioStream:
        return _MiniStream() if input else self.out_stream

    def terminate(self) -> None:
        pass


async def test_real_audio_device_integration_and_barge_in() -> None:
    arb_ref: list[AudioOutputArbitrator] = []
    host = _MiniHost(lambda _: arb_ref[0].cancel_current())
    with AudioDevice(_make_cfg(drain_ms=80), pa_factory=lambda: host) as dev:
        arb = AudioOutputArbitrator(dev)
        arb_ref.append(arb)
        assert await arb.play_f32_stream([_tone(), _tone(), _tone()], 16000) is False
        assert len(host.out_stream.writes) == 1 and not dev.is_capture_gated
