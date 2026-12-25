from __future__ import annotations

import asyncio
import concurrent.futures
import math
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from audio.pcm import load_wav_mono_f32, resample_stream_to_stereo_s16
from core.config import AudioConfig

_BRIDGE_QUEUE_MAXSIZE = 8
_BRIDGE_POLL_S = 0.05
_WAV_FRAME_MS = 80


class PlaybackDevice(Protocol):
    @property
    def config(self) -> AudioConfig: ...
    def set_capture_gated(self, gated: bool) -> None: ...
    def submit_playback(
        self,
        chunks: Iterable[bytes],
        *,
        on_first_write: Callable[[], None] | None = None,
        cancel_events: Sequence[threading.Event] = (),
    ) -> concurrent.futures.Future[bool]: ...
    def cancel_playback(self) -> None: ...


@runtime_checkable
class _Closeable(Protocol):
    def close(self) -> None: ...


@runtime_checkable
class _AsyncCloseable(Protocol):
    async def aclose(self) -> None: ...


def _any_set(events: tuple[threading.Event, ...]) -> bool:
    return any(ev.is_set() for ev in events)


@dataclass(frozen=True, slots=True)
class _ActivePlayback:
    cancel_event: threading.Event
    cancel_events: tuple[threading.Event, ...]
    loop: asyncio.AbstractEventLoop
    wake: asyncio.Event

    def is_cancelled(self) -> bool:
        return _any_set(self.cancel_events)


def _validate_sample_rate(src_rate: int) -> None:
    if isinstance(src_rate, bool) or src_rate <= 0:
        raise ValueError(f"src_rate must be > 0, got {src_rate}")


def _notify_event(loop: asyncio.AbstractEventLoop, event: asyncio.Event) -> None:
    with suppress(RuntimeError):
        loop.call_soon_threadsafe(event.set)


def _resample_cancellable(
    chunks: Iterable[NDArray[np.float32]],
    src_rate: int,
    dst_rate: int,
    drain_silence_ms: int,
    cancel_events: tuple[threading.Event, ...],
) -> Iterator[bytes]:
    def _guarded_input() -> Iterator[NDArray[np.float32]]:
        it = iter(chunks)
        try:
            for chunk in it:
                if _any_set(cancel_events):
                    return
                yield chunk
        finally:
            if isinstance(it, _Closeable):
                it.close()

    pcm_iter = resample_stream_to_stereo_s16(
        _guarded_input(), src_rate=src_rate, dst_rate=dst_rate, drain_silence_ms=0
    )
    emitted = False
    try:
        for frame in pcm_iter:
            # Drop resampler tail when cancelled mid-stream or on producer error
            if _any_set(cancel_events):
                return
            if frame:
                emitted = True
                yield frame
    finally:
        if isinstance(pcm_iter, _Closeable):
            pcm_iter.close()

    if emitted and drain_silence_ms > 0 and not _any_set(cancel_events):
        frames = round(dst_rate * drain_silence_ms / 1000.0)
        if frames > 0:
            yield bytes(frames * 4)


def _iter_bridge_queue(
    bridge_queue: queue.Queue[NDArray[np.float32] | None],
    cancel_events: tuple[threading.Event, ...],
    on_pop: Callable[[], None],
) -> Iterator[NDArray[np.float32]]:
    while not _any_set(cancel_events):
        try:
            item = bridge_queue.get(timeout=_BRIDGE_POLL_S)
        except queue.Empty:
            continue
        on_pop()
        if item is None or _any_set(cancel_events):
            return
        yield item


def _signal_bridge_stop(
    bridge_queue: queue.Queue[NDArray[np.float32] | None],
    run_cancel: threading.Event,
) -> None:
    # Set cancel before pushing None so Thread 3 never emits drain silence or on_first_write
    run_cancel.set()
    while True:
        try:
            bridge_queue.put_nowait(None)
            return
        except queue.Full:
            with suppress(queue.Empty):
                bridge_queue.get_nowait()


def _iter_f32_frames(samples: NDArray[np.float32], src_rate: int) -> Iterator[NDArray[np.float32]]:
    frame_len = max(1, round(src_rate * _WAV_FRAME_MS / 1000.0))
    for offset in range(0, samples.size, frame_len):
        yield samples[offset : offset + frame_len]


def _iter_alarm_frames(
    samples: NDArray[np.float32], src_rate: int, limit_s: float, clock: Callable[[], float]
) -> Iterator[NDArray[np.float32]]:
    if samples.size == 0:
        return
    deadline = clock() + limit_s
    remaining = max(1, round(src_rate * limit_s))
    while remaining > 0:
        for frame in _iter_f32_frames(samples, src_rate):
            if remaining <= 0 or clock() >= deadline:
                return
            if frame.size > remaining:
                frame = frame[:remaining]
            remaining -= frame.size
            yield frame


async def _next_chunk(chunks: AsyncIterator[NDArray[np.float32]]) -> NDArray[np.float32]:
    return await anext(chunks)


async def _cancel_pending_task[T](task: asyncio.Task[T]) -> None:
    if not task.done():
        task.cancel()
    # Wait via asyncio.wait so repeated outer cancels do not abort task before aclose()
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            cancelled = exc
    if not task.cancelled():
        # Retrieve completed exception to avoid unhandled task warnings during teardown
        task.exception()
    if cancelled is not None:
        raise cancelled


async def _await_task_or_stop(
    task: asyncio.Task[NDArray[np.float32]],
    wake: asyncio.Event,
    should_stop: Callable[[], bool],
) -> bool:
    while not task.done():
        wake.clear()
        if should_stop():
            return False
        wake_task = asyncio.create_task(wake.wait())
        try:
            await asyncio.wait((task, wake_task), return_when=asyncio.FIRST_COMPLETED)
        finally:
            await _cancel_pending_task(wake_task)
    return True


async def _settle_uninterruptibly(
    future: concurrent.futures.Future[bool], done: asyncio.Event
) -> None:
    # Keep awaiting until Thread 3 exits so capture is never un-gated while speaker I/O is active
    while not future.done():
        with suppress(asyncio.CancelledError):
            await done.wait()


class AudioOutputArbitrator:
    def __init__(
        self, device: PlaybackDevice, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._device = device
        self._clock = clock
        self._lock = asyncio.Lock()
        self._active_lock = threading.RLock()
        self._active: _ActivePlayback | None = None

    def cancel_current(self) -> None:
        with self._active_lock:
            active = self._active
            if active is None:
                return
            active.cancel_event.set()
            _notify_event(active.loop, active.wake)
            self._device.cancel_playback()

    @asynccontextmanager
    async def _playback_session(
        self, *, gate_capture: bool, cancel_event: threading.Event | None
    ) -> AsyncIterator[_ActivePlayback | None]:
        async with self._lock:
            if cancel_event is not None and cancel_event.is_set():
                yield None
                return
            run_cancel = threading.Event()
            cancel_events = (run_cancel,) if cancel_event is None else (run_cancel, cancel_event)
            active = _ActivePlayback(
                cancel_event=run_cancel,
                cancel_events=cancel_events,
                loop=asyncio.get_running_loop(),
                wake=asyncio.Event(),
            )
            with self._active_lock:
                self._active = active
            if gate_capture:
                self._device.set_capture_gated(True)
            try:
                yield active
            finally:
                with self._active_lock:
                    self._active = None
                if gate_capture:
                    self._device.set_capture_gated(False)

    def _submit_pcm(
        self,
        chunks: Iterable[NDArray[np.float32]],
        src_rate: int,
        active: _ActivePlayback,
        on_first_write: Callable[[], None] | None,
    ) -> tuple[concurrent.futures.Future[bool], asyncio.Event]:
        done = asyncio.Event()
        with self._active_lock:
            if active.is_cancelled():
                if isinstance(chunks, _Closeable):
                    chunks.close()
                future: concurrent.futures.Future[bool] = concurrent.futures.Future()
                future.set_result(False)
                done.set()
                return future, done
            cfg = self._device.config
            pcm = _resample_cancellable(
                chunks, src_rate, cfg.sample_rate, cfg.drain_silence_ms, active.cancel_events
            )
            future = self._device.submit_playback(
                pcm, on_first_write=on_first_write, cancel_events=active.cancel_events
            )

        def _on_done(_fut: concurrent.futures.Future[bool]) -> None:
            _notify_event(active.loop, done)
            _notify_event(active.loop, active.wake)

        future.add_done_callback(_on_done)
        return future, done

    async def play_f32_stream(
        self,
        chunks: Iterable[NDArray[np.float32]],
        src_rate: int,
        *,
        gate_capture: bool = True,
        on_first_write: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        _validate_sample_rate(src_rate)
        if cancel_event is not None and cancel_event.is_set():
            return False
        async with self._playback_session(
            gate_capture=gate_capture, cancel_event=cancel_event
        ) as active:
            if active is None:
                return False
            future, done = self._submit_pcm(chunks, src_rate, active, on_first_write)
            try:
                await done.wait()
            except BaseException:
                self.cancel_current()
                await _settle_uninterruptibly(future, done)
                raise
            return future.result()

    async def play_async_f32_stream(
        self,
        chunks: AsyncIterator[NDArray[np.float32]],
        src_rate: int,
        *,
        gate_capture: bool = True,
        on_first_write: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        try:
            _validate_sample_rate(src_rate)
            if cancel_event is not None and cancel_event.is_set():
                return False
            async with self._playback_session(
                gate_capture=gate_capture, cancel_event=cancel_event
            ) as active:
                if active is None:
                    return False
                bridge_queue: queue.Queue[NDArray[np.float32] | None] = queue.Queue(
                    maxsize=_BRIDGE_QUEUE_MAXSIZE
                )
                bridge_iter = _iter_bridge_queue(
                    bridge_queue,
                    active.cancel_events,
                    lambda: _notify_event(active.loop, active.wake),
                )
                future, done = self._submit_pcm(bridge_iter, src_rate, active, on_first_write)
                try:
                    await self._pump_async_chunks(chunks, bridge_queue, active, future)
                    await done.wait()
                except BaseException:
                    _signal_bridge_stop(bridge_queue, active.cancel_event)
                    if not future.done():
                        self.cancel_current()
                    await _settle_uninterruptibly(future, done)
                    raise
                return future.result()
        finally:
            if isinstance(chunks, _AsyncCloseable):
                await chunks.aclose()

    async def _pump_async_chunks(
        self,
        chunks: AsyncIterator[NDArray[np.float32]],
        bridge_queue: queue.Queue[NDArray[np.float32] | None],
        active: _ActivePlayback,
        future: concurrent.futures.Future[bool],
    ) -> None:
        def _should_stop() -> bool:
            return future.done() or active.is_cancelled()

        async def _put_item(item: NDArray[np.float32] | None) -> bool:
            while not _should_stop():
                active.wake.clear()
                try:
                    bridge_queue.put_nowait(item)
                    return True
                except queue.Full:
                    if _should_stop():
                        return False
                    await active.wake.wait()
            return False

        pending_next: asyncio.Task[NDArray[np.float32]] | None = None
        completed_cleanly = False
        try:
            while not _should_stop():
                pending_next = asyncio.create_task(_next_chunk(chunks))
                if not await _await_task_or_stop(pending_next, active.wake, _should_stop):
                    return
                finished = pending_next
                pending_next = None
                try:
                    chunk = finished.result()
                except StopAsyncIteration:
                    break
                if not await _put_item(chunk):
                    return

            if not _should_stop() and await _put_item(None):
                completed_cleanly = True
        finally:
            if not completed_cleanly:
                _signal_bridge_stop(bridge_queue, active.cancel_event)
                if not future.done():
                    self.cancel_current()
            if pending_next is not None:
                await _cancel_pending_task(pending_next)

    async def play_wav(
        self,
        path: Path,
        *,
        gate_capture: bool = True,
        on_first_write: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return False
        samples, src_rate = await asyncio.to_thread(load_wav_mono_f32, path)
        return await self.play_f32_stream(
            _iter_f32_frames(samples, src_rate),
            src_rate,
            gate_capture=gate_capture,
            on_first_write=on_first_write,
            cancel_event=cancel_event,
        )

    async def play_alarm(
        self,
        path: Path,
        *,
        max_seconds: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> bool:
        limit_s = self._device.config.alarm_max_seconds if max_seconds is None else max_seconds
        if isinstance(limit_s, bool) or not math.isfinite(limit_s) or limit_s <= 0:
            raise ValueError(f"max_seconds must be finite and > 0, got {limit_s}")
        if cancel_event is not None and cancel_event.is_set():
            return False
        samples, src_rate = await asyncio.to_thread(load_wav_mono_f32, path)
        if samples.size == 0:
            raise ValueError(f"Alarm WAV {path} contains no audio samples")
        return await self.play_f32_stream(
            _iter_alarm_frames(samples, src_rate, limit_s, self._clock),
            src_rate,
            gate_capture=False,
            cancel_event=cancel_event,
        )
