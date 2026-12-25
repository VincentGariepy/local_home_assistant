from __future__ import annotations

import math
import queue
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from audio.device import AudioDevice
from audio.pcm import AudioStream
from core.config import AudioConfig


def _make_cfg(*, channels: int = 2, pre_trigger_ms: int = 0) -> AudioConfig:
    return AudioConfig(
        device_name_match="ReSpeaker Lite",
        sample_rate=16000,
        channels=channels,
        capture_channel=0,
        chunk_samples=1280,
        drain_silence_ms=80,
        follow_up_seconds=15.0,
        wake_speech_check_seconds=0.55,
        pre_trigger_buffer_ms=pre_trigger_ms,
        alarm_max_seconds=2.0,
        alarm_sound_path="audio/rooster_alarm.wav",
        fillers_dir="audio/fillers",
    )


def _stereo_frame(ch0: int, ch1: int, n_samples: int = 1280) -> bytes:
    arr = np.empty((n_samples, 2), dtype="<i2")
    arr[:, 0] = ch0
    arr[:, 1] = ch1
    return arr.tobytes()


class _FakeStream:
    def __init__(
        self,
        host: _FakeHost,
        *,
        in_queue: queue.Queue[bytes | OSError] | None = None,
        write_hook: Callable[[bytes], None] | None = None,
        stop_error: bool = False,
    ) -> None:
        self._host = host
        self._in_queue = in_queue
        self.write_hook = write_hook
        self._stop_error = stop_error
        self.writes: list[bytes] = []
        self.overflow_flags: list[bool] = []
        self.read_count = 0

    def read(self, num_frames: int, exception_on_overflow: bool = True) -> bytes:
        assert self._in_queue is not None
        self.overflow_flags.append(exception_on_overflow)
        with self._host.enter_io():
            try:
                item = self._in_queue.get(timeout=0.02)
            except queue.Empty:
                return b""
        if isinstance(item, OSError):
            raise item
        self.read_count += 1
        return item

    def write(self, frames: bytes) -> None:
        with self._host.enter_io():
            if self.write_hook is not None:
                self.write_hook(frames)
            self.writes.append(frames)

    def get_read_available(self) -> int:
        return 0

    def start_stream(self) -> None:
        pass

    def stop_stream(self) -> None:
        if self._stop_error:
            raise OSError("usb gone")

    def close(self) -> None:
        pass


class _FakeHost:
    def __init__(
        self,
        *,
        write_hook: Callable[[bytes], None] | None = None,
        stop_error: bool = False,
    ) -> None:
        self.in_queue: queue.Queue[bytes | OSError] = queue.Queue()
        self._write_hook = write_hook
        self._stop_error = stop_error
        self._io_lock = threading.Lock()
        self.active_io = 0
        self.terminated = False
        self.terminated_during_io = False
        self.in_stream: _FakeStream | None = None
        self.out_stream: _FakeStream | None = None
        self._devices: list[dict[str, object]] = [
            {"name": "HDMI", "maxInputChannels": 0, "maxOutputChannels": 2},
            {"name": "ReSpeaker Lite: USB Audio", "maxInputChannels": 2, "maxOutputChannels": 2},
        ]

    def feed(self, *items: bytes | OSError) -> None:
        for item in items:
            self.in_queue.put(item)

    @contextmanager
    def enter_io(self) -> Iterator[None]:
        with self._io_lock:
            self.active_io += 1
        try:
            yield
        finally:
            with self._io_lock:
                self.active_io -= 1

    def get_device_count(self) -> int:
        return len(self._devices)

    def get_device_info_by_index(self, device_index: int) -> Mapping[str, object]:
        return self._devices[device_index]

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
        assert (rate, channels, frames_per_buffer) == (16000, 2, 1280)
        if input:
            assert input_device_index == 1
            self.in_stream = _FakeStream(
                self, in_queue=self.in_queue, stop_error=self._stop_error
            )
            return self.in_stream
        assert output and output_device_index == 1
        self.out_stream = _FakeStream(
            self, write_hook=self._write_hook, stop_error=self._stop_error
        )
        return self.out_stream

    def terminate(self) -> None:
        with self._io_lock:
            if self.active_io > 0:
                self.terminated_during_io = True
        self.terminated = True


def _wait_until(pred: Callable[[], bool], timeout: float = 2.0) -> None:
    end = time.monotonic() + timeout
    while not pred():
        assert time.monotonic() < end, "Timed out waiting for condition"
        time.sleep(0.01)


def _blocking_consumer(
    trigger_val: int,
    received: list[int],
) -> tuple[Callable[[NDArray[np.int16]], None], threading.Event, threading.Event]:
    hit = threading.Event()
    release = threading.Event()

    def consumer(frame: NDArray[np.int16]) -> None:
        val = int(frame[0])
        received.append(val)
        if val == trigger_val:
            hit.set()
            release.wait(timeout=2.0)

    return consumer, hit, release


def _blocking_write_hook() -> tuple[Callable[[bytes], None], threading.Event, threading.Event]:
    entered = threading.Event()
    release = threading.Event()

    def hook(_: bytes) -> None:
        if not entered.is_set():
            entered.set()
            release.wait(timeout=2.0)

    return hook, entered, release


def test_init_validation() -> None:
    with pytest.raises(ValueError, match="2 channels"):
        AudioDevice(_make_cfg(channels=1), pa_factory=_FakeHost)
    for bad in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="recovery_poll_s"):
            AudioDevice(_make_cfg(), pa_factory=_FakeHost, recovery_poll_s=bad)
        with pytest.raises(ValueError, match="recovery_timeout_s"):
            AudioDevice(_make_cfg(), pa_factory=_FakeHost, recovery_timeout_s=bad)
    with pytest.raises(ValueError, match="capture_queue_maxsize"):
        AudioDevice(_make_cfg(), pa_factory=_FakeHost, capture_queue_maxsize=0)


def test_capture_ch0_extraction_and_overflow_flag() -> None:
    host = _FakeHost()
    received: list[int] = []
    with AudioDevice(_make_cfg(), pa_factory=lambda: host) as dev:
        assert dev.is_healthy
        dev.set_capture_consumer(lambda frame: received.append(int(frame[0])))
        host.feed(_stereo_frame(11, -11), _stereo_frame(22, -22))
        _wait_until(lambda: received == [11, 22])
        assert host.in_stream is not None
        assert all(flag is False for flag in host.in_stream.overflow_flags)
    assert host.terminated
    assert not host.terminated_during_io
    assert not dev.is_healthy


def test_capture_gate_drains_on_both_true_and_false() -> None:
    host = _FakeHost()
    received: list[int] = []
    consumer, first_hit, release = _blocking_consumer(1, received)

    with AudioDevice(_make_cfg(), pa_factory=lambda: host) as dev:
        dev.set_capture_consumer(consumer)
        host.feed(_stereo_frame(1, -1))
        assert first_hit.wait(timeout=2.0)
        # Frame 2 sits queued behind blocked frame 1; gating True must drain it immediately
        host.feed(_stereo_frame(2, -2))
        _wait_until(lambda: host.in_stream is not None and host.in_stream.read_count >= 2)
        dev.set_capture_gated(True)
        # bool() prevents mypy warn_unreachable from narrowing the @property across mutation
        assert bool(dev.is_capture_gated)
        release.set()

        # While gated, ALSA reads continue and frames are discarded
        host.feed(_stereo_frame(3, -3), _stereo_frame(4, -4))
        _wait_until(lambda: host.in_stream is not None and host.in_stream.read_count >= 4)
        assert received == [1]

        dev.set_capture_gated(False)
        assert not dev.is_capture_gated
        host.feed(_stereo_frame(5, -5))
        _wait_until(lambda: received == [1, 5])


def test_atomic_replay_pre_trigger_preserves_order_without_duplicates() -> None:
    host = _FakeHost()
    wake_seen: list[int] = []
    stt_frames: list[int] = []
    wake_consumer, wake_hit, allow_wake_exit = _blocking_consumer(1, wake_seen)

    with AudioDevice(_make_cfg(pre_trigger_ms=240), pa_factory=lambda: host) as dev:
        dev.set_capture_consumer(wake_consumer)
        host.feed(_stereo_frame(1, -1))
        assert wake_hit.wait(timeout=2.0)
        # Frames 2 and 3 land in both _pre_trigger and _capture_buf while wake callback holds
        host.feed(_stereo_frame(2, -2), _stereo_frame(3, -3))
        _wait_until(lambda: host.in_stream is not None and host.in_stream.read_count >= 3)
        assert [int(f[0]) for f in dev.snapshot_pre_trigger()] == [1, 2, 3]

        dev.set_capture_consumer(
            lambda frame: stt_frames.append(int(frame[0])),
            replay_pre_trigger=True,
        )
        assert dev.snapshot_pre_trigger() == ()
        allow_wake_exit.set()
        host.feed(_stereo_frame(4, -4))
        _wait_until(lambda: stt_frames == [1, 2, 3, 4])

        dev.clear_pre_trigger()
        assert dev.snapshot_pre_trigger() == ()


def test_bounded_capture_queue_drops_oldest_on_backpressure() -> None:
    host = _FakeHost()
    seen: list[int] = []
    swapped: list[int] = []
    slow_consumer, first_hit, release = _blocking_consumer(1, seen)

    with AudioDevice(_make_cfg(), pa_factory=lambda: host, capture_queue_maxsize=2) as dev:
        dev.set_capture_consumer(slow_consumer)
        host.feed(_stereo_frame(1, 0))
        assert first_hit.wait(timeout=2.0)
        host.feed(*(_stereo_frame(v, -v) for v in (2, 3, 4, 5)))
        _wait_until(lambda: host.in_stream is not None and host.in_stream.read_count >= 5)
        # With pre_trigger_buffer_ms=0 and drain=False, replay_pre_trigger keeps queued frames
        dev.set_capture_consumer(
            lambda frame: swapped.append(int(frame[0])), drain=False, replay_pre_trigger=True
        )
        release.set()
        _wait_until(lambda: swapped == [4, 5])
        assert seen == [1]


def test_consumer_exception_is_isolated() -> None:
    host = _FakeHost()
    received: list[int] = []
    should_fail = [True]

    def flaky_consumer(frame: NDArray[np.int16]) -> None:
        if should_fail[0]:
            should_fail[0] = False
            raise RuntimeError("transient callback failure")
        received.append(int(frame[0]))

    with AudioDevice(_make_cfg(), pa_factory=lambda: host) as dev:
        dev.set_capture_consumer(flaky_consumer)
        host.feed(_stereo_frame(10, -10), _stereo_frame(20, -20))
        _wait_until(lambda: received == [20])


def test_playback_slicing_first_write_cancel_events_and_alignment() -> None:
    write_hook, first_written, allow_next = _blocking_write_hook()
    host = _FakeHost(write_hook=write_hook)
    with AudioDevice(_make_cfg(), pa_factory=lambda: host) as dev:
        first_calls: list[int] = []
        cancel_ev = threading.Event()
        # 3 chunks (15360 bytes) in one buffer must be sliced into 5120-byte writes
        big_pcm = b"\x01\x00\x01\x00" * (1280 * 3)
        fut = dev.submit_playback(
            [big_pcm],
            on_first_write=lambda: first_calls.append(1),
            cancel_events=(cancel_ev,),
        )
        assert first_written.wait(timeout=2.0)
        cancel_ev.set()
        allow_next.set()
        assert fut.result(timeout=2.0) is False
        assert len(first_calls) == 1
        assert host.out_stream is not None
        assert len(host.out_stream.writes) == 1
        assert len(host.out_stream.writes[0]) == 1280 * 4

        bad_fut = dev.submit_playback([b"\x01\x02\x03"])
        with pytest.raises(ValueError, match="multiple of 4"):
            bad_fut.result(timeout=2.0)


def test_coordinated_usb_reset_recovery_input_and_output(tmp_path: Path) -> None:
    card_path = tmp_path / "Lite"
    blocking_write, write_entered, release_write = _blocking_write_hook()
    fail_out_once = [True]

    def failing_out_write(_: bytes) -> None:
        if fail_out_once[0]:
            fail_out_once[0] = False
            raise OSError("output usb reset")

    hosts = [
        _FakeHost(write_hook=blocking_write, stop_error=True),
        _FakeHost(write_hook=failing_out_write),
        _FakeHost(),
    ]
    host_iter = iter(hosts)
    now = [0.0]
    polls = [0]

    def fake_sleep(dt: float) -> None:
        now[0] += dt
        polls[0] += 1
        if polls[0] == 2:
            card_path.write_text("ready")

    received: list[int] = []
    with AudioDevice(
        _make_cfg(),
        pa_factory=lambda: next(host_iter),
        card_ready_path=card_path,
        recovery_poll_s=0.1,
        recovery_timeout_s=2.0,
        clock=lambda: now[0],
        sleep=fake_sleep,
    ) as dev:
        dev.set_capture_consumer(lambda frame: received.append(int(frame[0])))
        fut1 = dev.submit_playback([b"\x01\x00\x01\x00" * 16])
        assert write_entered.wait(timeout=2.0)
        hosts[0].feed(OSError("input usb disconnect"))
        release_write.set()
        assert fut1.result(timeout=2.0) is True
        _wait_until(lambda: dev.recovery_count == 1)
        assert hosts[0].terminated and not hosts[0].terminated_during_io
        hosts[1].feed(_stereo_frame(77, 0))
        _wait_until(lambda: received == [77])

        fut2 = dev.submit_playback([b"\x02\x00\x02\x00" * 16])
        assert fut2.result(timeout=2.0) is True
        assert dev.recovery_count == 2 and dev.is_healthy
        assert hosts[2].out_stream is not None and len(hosts[2].out_stream.writes) == 1


def test_recovery_timeout_wedged_io_sets_unhealthy_without_terminate(tmp_path: Path) -> None:
    wedged_write, write_entered, release_write = _blocking_write_hook()
    host = _FakeHost(write_hook=wedged_write)
    with AudioDevice(
        _make_cfg(),
        pa_factory=lambda: host,
        card_ready_path=tmp_path / "Lite",
        recovery_poll_s=0.05,
        recovery_timeout_s=0.15,
    ) as dev:
        fut = dev.submit_playback([b"\x01\x00\x01\x00" * 16])
        assert write_entered.wait(timeout=2.0)
        host.feed(OSError("input usb disconnect"))
        _wait_until(lambda: not dev.is_healthy)
        assert dev.fatal_error is not None and dev.recovery_count == 0
        assert not host.terminated and not host.terminated_during_io
        release_write.set()
        assert fut.result(timeout=2.0) is True


def test_close_drains_queued_playback_futures() -> None:
    slow_write, write_entered, release_write = _blocking_write_hook()
    host = _FakeHost(write_hook=slow_write)
    dev = AudioDevice(_make_cfg(), pa_factory=lambda: host)
    dev.start()
    fut1 = dev.submit_playback([b"\x01\x00\x01\x00" * 16])
    assert write_entered.wait(timeout=2.0)
    fut2 = dev.submit_playback([b"\x02\x00\x02\x00" * 16])
    close_thread = threading.Thread(target=dev.close)
    close_thread.start()
    _wait_until(lambda: not dev.is_healthy)
    release_write.set()
    close_thread.join(timeout=2.0)
    assert not close_thread.is_alive()
    assert fut1.done()
    assert fut2.result(timeout=1.0) is False
