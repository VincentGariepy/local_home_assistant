from __future__ import annotations

import concurrent.futures
import logging
import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Protocol, cast, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from audio.pcm import AudioHost, AudioStream, extract_channel_s16, find_device_index
from core.config import AudioConfig

logger = logging.getLogger(__name__)

CaptureConsumer = Callable[[NDArray[np.int16]], None]

_PA_INT16 = 8


@runtime_checkable
class _Closeable(Protocol):
    def close(self) -> None: ...


def _close_streams_and_host(
    input_stream: AudioStream | None,
    output_stream: AudioStream | None,
    pa: AudioHost | None,
) -> None:
    for stream in (input_stream, output_stream):
        if stream is None:
            continue
        with suppress(OSError):
            stream.stop_stream()
        with suppress(OSError):
            stream.close()
    if pa is not None:
        with suppress(OSError):
            pa.terminate()


@dataclass(frozen=True, slots=True)
class _HardwareHandles:
    pa: AudioHost
    input_stream: AudioStream
    output_stream: AudioStream

    def close(self) -> None:
        _close_streams_and_host(self.input_stream, self.output_stream, self.pa)


@dataclass(slots=True)
class _PlaybackJob:
    chunks: Iterable[bytes]
    on_first_write: Callable[[], None] | None
    internal_cancel: threading.Event
    cancel_events: tuple[threading.Event, ...]
    future: concurrent.futures.Future[bool]

    def is_cancelled(self, stop_event: threading.Event) -> bool:
        if stop_event.is_set() or self.internal_cancel.is_set():
            return True
        return any(event.is_set() for event in self.cancel_events)


class AudioDevice:
    def __init__(
        self,
        cfg: AudioConfig,
        *,
        pa_factory: Callable[[], AudioHost] | None = None,
        card_ready_path: Path = Path("/proc/asound/Lite"),
        recovery_poll_s: float = 0.25,
        recovery_timeout_s: float = 15.0,
        capture_queue_maxsize: int = 32,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if cfg.channels != 2:
            raise ValueError(f"ReSpeaker Lite requires 2 channels, got {cfg.channels}")
        if not math.isfinite(recovery_poll_s) or recovery_poll_s <= 0:
            raise ValueError(f"recovery_poll_s must be finite and > 0, got {recovery_poll_s}")
        if not math.isfinite(recovery_timeout_s) or recovery_timeout_s <= 0:
            raise ValueError(f"recovery_timeout_s must be finite and > 0, got {recovery_timeout_s}")
        if isinstance(capture_queue_maxsize, bool) or capture_queue_maxsize <= 0:
            raise ValueError(f"capture_queue_maxsize must be > 0, got {capture_queue_maxsize}")

        self._cfg = cfg
        self._pa_factory = pa_factory
        self._card_ready_path = card_ready_path
        self._recovery_poll_s = recovery_poll_s
        self._recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self._sleep = sleep

        self._hw_cond = threading.Condition()
        self._hw: _HardwareHandles | None = None
        self._generation = 0
        self._active_io = 0
        self._recovering = False
        self._recovery_count = 0
        self._fatal_error: OSError | None = None

        self._capture_cond = threading.Condition()
        self._capture_buf: deque[NDArray[np.int16]] = deque(maxlen=capture_queue_maxsize)
        self._replay_buf: deque[NDArray[np.int16]] = deque()
        self._gated = False
        self._consumer: CaptureConsumer | None = None
        self._pre_trigger: deque[NDArray[np.int16]] | None = None
        if cfg.pre_trigger_buffer_ms > 0:
            pre_chunks = math.ceil(
                (cfg.pre_trigger_buffer_ms * cfg.sample_rate) / (1000 * cfg.chunk_samples)
            )
            self._pre_trigger = deque(maxlen=max(1, pre_chunks))

        self._playback_lock = threading.Lock()
        self._playback_cancel = threading.Event()
        self._playback_queue: queue.Queue[_PlaybackJob | None] = queue.Queue()

        self._stop_event = threading.Event()
        self._started = False
        self._closed = False
        self._io_threads: tuple[threading.Thread, ...] = ()
        self._consumer_thread: threading.Thread | None = None

    @property
    def config(self) -> AudioConfig:
        return self._cfg

    @property
    def is_capture_gated(self) -> bool:
        with self._capture_cond:
            return self._gated

    @property
    def recovery_count(self) -> int:
        with self._hw_cond:
            return self._recovery_count

    @property
    def fatal_error(self) -> OSError | None:
        with self._hw_cond:
            return self._fatal_error

    @property
    def is_healthy(self) -> bool:
        with self._hw_cond:
            return self._started and not self._stop_event.is_set() and self._fatal_error is None

    def start(self) -> None:
        if self._closed or self._started:
            raise RuntimeError("AudioDevice is already started or closed")
        handles = self._open_hardware()
        with self._hw_cond:
            self._hw = handles
            self._generation = 1
            self._started = True

        def _daemon(name: str, target: Callable[[], None]) -> threading.Thread:
            return threading.Thread(target=target, name=name, daemon=True)

        capture_thread = _daemon("audio-capture", self._capture_loop)
        consumer_thread = _daemon("audio-consumer", self._consumer_loop)
        playback_thread = _daemon("audio-playback", self._playback_loop)
        self._io_threads = (capture_thread, playback_thread)
        self._consumer_thread = consumer_thread

        for thread in (capture_thread, consumer_thread, playback_thread):
            thread.start()

    def close(self) -> None:
        with self._playback_lock:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()
            self._playback_cancel.set()
            self._playback_cancel = threading.Event()
            self._playback_queue.put(None)

        with self._capture_cond:
            self._capture_cond.notify_all()
        with self._hw_cond:
            self._hw_cond.notify_all()

        for thread in self._io_threads:
            thread.join(timeout=2.0)
        if self._consumer_thread is not None:
            self._consumer_thread.join(timeout=2.0)

        self._drain_playback_queue()

        # Never call pa.terminate() while an I/O thread is still inside PortAudio C calls
        if any(thread.is_alive() for thread in self._io_threads):
            logger.warning("Audio I/O thread did not exit before close timeout; skipping terminate")
            return

        with self._hw_cond:
            handles = self._hw
            self._hw = None
        if handles is not None:
            handles.close()

    def __enter__(self) -> AudioDevice:
        self.start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()

    def set_capture_gated(self, gated: bool) -> None:
        with self._capture_cond:
            self._gated = gated
            self._capture_buf.clear()
            self._replay_buf.clear()

    def set_capture_consumer(
        self,
        consumer: CaptureConsumer | None,
        *,
        drain: bool = True,
        replay_pre_trigger: bool = False,
    ) -> None:
        with self._capture_cond:
            self._consumer = consumer
            if replay_pre_trigger and self._pre_trigger is not None:
                self._capture_buf.clear()
                self._replay_buf.clear()
                self._replay_buf.extend(self._pre_trigger)
                self._pre_trigger.clear()
                if self._replay_buf:
                    self._capture_cond.notify()
            elif drain:
                self._capture_buf.clear()
                self._replay_buf.clear()

    def snapshot_pre_trigger(self) -> tuple[NDArray[np.int16], ...]:
        with self._capture_cond:
            if self._pre_trigger is None:
                return ()
            return tuple(self._pre_trigger)

    def clear_pre_trigger(self) -> None:
        with self._capture_cond:
            if self._pre_trigger is not None:
                self._pre_trigger.clear()

    def submit_playback(
        self,
        chunks: Iterable[bytes],
        *,
        on_first_write: Callable[[], None] | None = None,
        cancel_events: Sequence[threading.Event] = (),
    ) -> concurrent.futures.Future[bool]:
        with self._playback_lock:
            if not self._started or self._stop_event.is_set():
                raise RuntimeError("AudioDevice is not running")
            future: concurrent.futures.Future[bool] = concurrent.futures.Future()
            job = _PlaybackJob(
                chunks=chunks,
                on_first_write=on_first_write,
                internal_cancel=self._playback_cancel,
                cancel_events=tuple(cancel_events),
                future=future,
            )
            self._playback_queue.put(job)
            return future

    def cancel_playback(self) -> None:
        with self._playback_lock:
            self._playback_cancel.set()
            self._playback_cancel = threading.Event()

    def _drain_playback_queue(self) -> None:
        with suppress(queue.Empty):
            while True:
                pending = self._playback_queue.get_nowait()
                if pending is not None and not pending.future.done():
                    pending.future.set_result(False)

    def _open_hardware(self) -> _HardwareHandles:
        pa: AudioHost | None = None
        input_stream: AudioStream | None = None
        output_stream: AudioStream | None = None
        try:
            if self._pa_factory is None:
                import pyaudio  # type: ignore[import-untyped]

                pa = cast(AudioHost, pyaudio.PyAudio())
                sample_format = int(pyaudio.paInt16)
            else:
                pa = self._pa_factory()
                sample_format = _PA_INT16

            device_index = find_device_index(
                pa, self._cfg.device_name_match, require_input=True, require_output=True
            )
            input_stream = pa.open(
                format=sample_format,
                channels=self._cfg.channels,
                rate=self._cfg.sample_rate,
                input=True,
                input_device_index=device_index,
                frames_per_buffer=self._cfg.chunk_samples,
            )
            output_stream = pa.open(
                format=sample_format,
                channels=self._cfg.channels,
                rate=self._cfg.sample_rate,
                output=True,
                output_device_index=device_index,
                frames_per_buffer=self._cfg.chunk_samples,
            )
        except BaseException:
            _close_streams_and_host(input_stream, output_stream, pa)
            raise
        return _HardwareHandles(pa=pa, input_stream=input_stream, output_stream=output_stream)

    def _acquire_stream(self, *, is_input: bool) -> tuple[AudioStream, int] | None:
        with self._hw_cond:
            while self._recovering and not self._stop_event.is_set():
                self._hw_cond.wait(timeout=0.1)
            if self._stop_event.is_set() or self._fatal_error is not None or self._hw is None:
                return None
            stream = self._hw.input_stream if is_input else self._hw.output_stream
            self._active_io += 1
            return stream, self._generation

    def _release_stream(self) -> None:
        with self._hw_cond:
            self._active_io -= 1
            if self._active_io == 0:
                self._hw_cond.notify_all()

    def _recover_hardware(self, failed_gen: int) -> bool:
        deadline = self._clock() + self._recovery_timeout_s
        discarded: _HardwareHandles | None = None

        with self._hw_cond:
            if self._stop_event.is_set() or self._fatal_error is not None:
                return False
            if self._generation != failed_gen:
                return True
            if self._recovering:
                while self._recovering and not self._stop_event.is_set():
                    self._hw_cond.wait(timeout=0.1)
                ok = not self._stop_event.is_set() and self._fatal_error is None
                return ok and self._generation != failed_gen
            self._recovering = True

            # Wait for the peer I/O thread to leave read()/write() before calling pa.terminate()
            while self._active_io > 0 and not self._stop_event.is_set():
                remaining = deadline - self._clock()
                if remaining <= 0:
                    err = OSError(
                        "Timed out waiting for active audio I/O to finish before USB reset"
                    )
                    logger.error("%s", err)
                    self._fatal_error = err
                    self._recovering = False
                    self._hw_cond.notify_all()
                    return False
                self._hw_cond.wait(timeout=min(0.1, remaining))

            if self._stop_event.is_set():
                self._recovering = False
                self._hw_cond.notify_all()
                return False

            old_handles = self._hw
            self._hw = None

        if old_handles is not None:
            old_handles.close()
        reopened = self._wait_and_reopen(deadline)

        with self._hw_cond:
            recovered = reopened is not None and not self._stop_event.is_set()
            if recovered and reopened is not None:
                self._hw = reopened
                self._generation += 1
                self._recovery_count += 1
            else:
                discarded = reopened
                if not self._stop_event.is_set() and self._fatal_error is None:
                    self._fatal_error = OSError(
                        f"Timed out waiting for audio device {self._card_ready_path}"
                    )
            self._recovering = False
            self._hw_cond.notify_all()

        if discarded is not None:
            discarded.close()
        return recovered

    def _wait_and_reopen(self, deadline: float) -> _HardwareHandles | None:
        while not self._stop_event.is_set():
            if self._card_ready_path.exists():
                try:
                    return self._open_hardware()
                except (OSError, RuntimeError) as exc:
                    logger.warning("Audio reopen attempt failed: %s", exc)
            remaining = deadline - self._clock()
            if remaining <= 0:
                logger.error("Timed out waiting for audio device %s", self._card_ready_path)
                return None
            self._sleep(min(self._recovery_poll_s, remaining))
        return None

    def _capture_loop(self) -> None:
        chunk_samples = self._cfg.chunk_samples
        channels = self._cfg.channels
        capture_channel = self._cfg.capture_channel

        while not self._stop_event.is_set():
            acquired = self._acquire_stream(is_input=True)
            if acquired is None:
                break
            stream, gen = acquired
            raw: bytes | None = None
            try:
                raw = stream.read(chunk_samples, exception_on_overflow=False)
            except OSError as exc:
                logger.warning("Audio capture read failed (gen=%d): %s", gen, exc)
                raw = None
            finally:
                self._release_stream()

            if raw is None:
                if not self._recover_hardware(gen):
                    break
                continue
            if self._stop_event.is_set() or not raw or self.is_capture_gated:
                continue

            frame = extract_channel_s16(raw, channels, capture_channel)
            if frame.size == 0:
                continue

            with self._capture_cond:
                if self._gated:
                    continue
                if self._pre_trigger is not None:
                    self._pre_trigger.append(frame)
                self._capture_buf.append(frame)
                self._capture_cond.notify()

    def _consumer_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._capture_cond:
                while (
                    not self._replay_buf
                    and not self._capture_buf
                    and not self._stop_event.is_set()
                ):
                    self._capture_cond.wait(timeout=0.1)
                if self._stop_event.is_set():
                    return
                if self._replay_buf:
                    frame = self._replay_buf.popleft()
                else:
                    frame = self._capture_buf.popleft()
                consumer = self._consumer
            if consumer is None:
                continue
            try:
                consumer(frame)
            except Exception:  # Isolate callback faults so capture and consumer thread stay alive
                logger.exception("Audio capture consumer raised an unhandled exception")

    def _playback_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    job = self._playback_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if job is None:
                    break
                try:
                    completed = self._run_playback_job(job)
                except Exception as exc:
                    if not job.future.done():
                        job.future.set_exception(exc)
                else:
                    if not job.future.done():
                        job.future.set_result(completed)
        finally:
            self._drain_playback_queue()

    def _run_playback_job(self, job: _PlaybackJob) -> bool:
        frame_bytes = self._cfg.channels * 2
        max_write_bytes = self._cfg.chunk_samples * frame_bytes
        wrote_any = False
        iterator = iter(job.chunks)
        try:
            for chunk in iterator:
                if job.is_cancelled(self._stop_event):
                    return False
                if not chunk:
                    continue
                if len(chunk) % frame_bytes != 0:
                    raise ValueError(
                        f"PCM chunk byte length {len(chunk)} is not a multiple of {frame_bytes}"
                    )
                for offset in range(0, len(chunk), max_write_bytes):
                    if job.is_cancelled(self._stop_event):
                        return False
                    if not wrote_any:
                        wrote_any = True
                        if job.on_first_write is not None:
                            job.on_first_write()
                    if not self._write_slice(chunk[offset : offset + max_write_bytes], job):
                        return False
            return not job.is_cancelled(self._stop_event)
        finally:
            if isinstance(iterator, _Closeable):
                iterator.close()

    def _write_slice(self, data: bytes, job: _PlaybackJob) -> bool:
        for attempt in range(2):
            if job.is_cancelled(self._stop_event):
                return False
            acquired = self._acquire_stream(is_input=False)
            if acquired is None:
                if self._stop_event.is_set():
                    return False
                raise OSError("Audio output stream is unavailable")
            stream, gen = acquired
            write_failed = False
            try:
                stream.write(data)
            except OSError as exc:
                logger.warning("Audio playback write failed (gen=%d): %s", gen, exc)
                write_failed = True
            finally:
                self._release_stream()

            if not write_failed:
                return True
            if self._stop_event.is_set() or job.is_cancelled(self._stop_event):
                return False
            if attempt == 1 or not self._recover_hardware(gen):
                raise OSError("Audio output write failed and device recovery failed")
        return False
