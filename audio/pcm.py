from __future__ import annotations

import wave
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import soxr  # type: ignore[import-untyped]
from numpy.typing import NDArray


class AudioStream(Protocol):
    def read(self, num_frames: int, exception_on_overflow: bool = True) -> bytes: ...
    def write(self, frames: bytes) -> None: ...
    def get_read_available(self) -> int: ...
    def start_stream(self) -> None: ...
    def stop_stream(self) -> None: ...
    def close(self) -> None: ...


class AudioDeviceQuery(Protocol):
    def get_device_count(self) -> int: ...
    def get_device_info_by_index(self, device_index: int) -> Mapping[str, object]: ...


class AudioHost(AudioDeviceQuery, Protocol):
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
    ) -> AudioStream: ...
    def terminate(self) -> None: ...


def _channel_count(info: Mapping[str, object], key: str) -> int:
    val = info.get(key, 0)
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return int(val)


def find_device_index(
    pa: AudioDeviceQuery,
    name_match: str,
    *,
    require_input: bool = False,
    require_output: bool = False,
) -> int:
    needle = name_match.lower()
    available: list[str] = []
    for idx in range(int(pa.get_device_count())):
        info = pa.get_device_info_by_index(idx)
        name = str(info.get("name", ""))
        in_ch = _channel_count(info, "maxInputChannels")
        out_ch = _channel_count(info, "maxOutputChannels")
        available.append(f"[{idx}] {name} (in={in_ch}, out={out_ch})")
        if (
            needle in name.lower()
            and (not require_input or in_ch > 0)
            and (not require_output or out_ch > 0)
        ):
            return idx
    listing = "\n  ".join(available) if available else "(none)"
    raise RuntimeError(f"Audio device {name_match!r} not found. Available:\n  {listing}")


@contextmanager
def open_pyaudio() -> Iterator[AudioHost]:
    import pyaudio  # type: ignore[import-untyped]

    pa = cast(AudioHost, pyaudio.PyAudio())
    try:
        yield pa
    finally:
        pa.terminate()


@contextmanager
def open_audio_stream(
    pa: AudioHost,
    dev_idx: int,
    rate: int,
    channels: int,
    *,
    is_input: bool,
    chunk_samples: int = 1024,
) -> Iterator[AudioStream]:
    import pyaudio

    stream = pa.open(
        format=int(pyaudio.paInt16),
        channels=channels,
        rate=rate,
        input=is_input,
        output=not is_input,
        input_device_index=dev_idx if is_input else None,
        output_device_index=None if is_input else dev_idx,
        frames_per_buffer=chunk_samples,
    )
    try:
        yield stream
    finally:
        try:
            stream.stop_stream()
        finally:
            stream.close()


def extract_channel_s16(raw: bytes, channels: int, capture_channel: int) -> NDArray[np.int16]:
    if channels <= 0 or not (0 <= capture_channel < channels):
        raise ValueError(
            f"invalid channel selection: capture_channel={capture_channel}, channels={channels}"
        )
    samples = np.frombuffer(raw, dtype="<i2")
    if samples.size % channels != 0:
        raise ValueError(f"PCM sample count {samples.size} is not divisible by channels={channels}")
    selected = samples.reshape(-1, channels)[:, capture_channel]
    return np.ascontiguousarray(selected, dtype=np.int16)


def load_wav_mono_f32(path: Path) -> tuple[NDArray[np.float32], int]:
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path} must be 16-bit PCM WAV, got {wav.getsampwidth() * 8}-bit")
        ch = wav.getnchannels()
        sr = wav.getframerate()
        raw = wav.readframes(wav.getnframes())
    return extract_channel_s16(raw, ch, 0).astype(np.float32) / 32768.0, sr


def _mono_f32_to_s16(mono_f32: NDArray[np.float32]) -> NDArray[np.int16]:
    arr = np.asarray(mono_f32, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.empty(0, dtype="<i2")
    clean = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.rint(np.clip(clean, -1.0, 1.0) * 32767.0).astype("<i2")


def to_stereo_int16(mono_f32: NDArray[np.float32]) -> bytes:
    samples = _mono_f32_to_s16(mono_f32)
    return b"" if samples.size == 0 else np.repeat(samples[:, None], 2, axis=1).tobytes()


def resample_stream_to_stereo_s16(
    chunks: Iterable[NDArray[np.float32]],
    src_rate: int,
    dst_rate: int = 16000,
    drain_silence_ms: int = 200,
) -> Iterator[bytes]:
    if src_rate <= 0 or dst_rate <= 0 or drain_silence_ms < 0:
        raise ValueError(
            f"invalid rates/drain: src={src_rate}, dst={dst_rate}, drain={drain_silence_ms}"
        )
    rs = soxr.ResampleStream(src_rate, dst_rate, 1, "float32") if src_rate != dst_rate else None
    for chunk in chunks:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue
        if rs is not None:
            out = np.asarray(rs.resample_chunk(arr, last=False), dtype=np.float32)
        else:
            out = arr
        if out.size > 0:
            yield to_stereo_int16(out)
    if rs is not None:
        tail = np.asarray(
            rs.resample_chunk(np.empty(0, dtype=np.float32), last=True),
            dtype=np.float32,
        )
        if tail.size > 0:
            yield to_stereo_int16(tail)
    if drain_silence_ms > 0:
        frames = round(dst_rate * drain_silence_ms / 1000.0)
        if frames > 0:
            yield bytes(frames * 4)


def write_wav_mono_s16(path: Path, samples_f32: NDArray[np.float32], sample_rate: int) -> None:
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(_mono_f32_to_s16(samples_f32).tobytes())
