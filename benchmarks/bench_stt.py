from __future__ import annotations

import argparse
import math
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import onnxruntime  # type: ignore[import-untyped]  # noqa: F401  # load before moonshine/oww
from numpy.typing import NDArray

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks import _audio as audio_io
from benchmarks._common import read_memory_mb, read_soc_temp_c
from core.config import AppConfig, load_config

_WAKE_RESIDUE_RE = re.compile(
    r"^[\s,.;:!?\"'-]*(?:hey[\s,]+)?(?:jarvis|babe)\b[\s,.;:!?]*", re.IGNORECASE
)
_WORD_RE = re.compile(r"[a-z0-9']+")
_FOLLOW_UP_FILLERS = frozenset({
    "uh", "um", "hmm", "hm", "mm", "mmm", "oh", "ah", "huh", "er", "erm", "uhh", "umm", "mhm",
})
_FOLLOW_UP_EXEMPTIONS = frozenset(
    {"stop", "thanks", "thank you", "yes", "no", "cancel", "bye", "done"}
)
QUEBEC_KEYWORDS = (
    "Blainville", "Montreal Biodome", "Quebec City", "Boulevard Saint-Laurent",
    "Laval", "Chantal", "Olivia",
)


class _TranscriptLine(Protocol):
    text: str
    start_time: float
    duration: float
    audio_data: Sequence[float] | None


class _TranscriptEvent(Protocol):
    line: _TranscriptLine | None


class _TranscriptionStream(AbstractContextManager["_TranscriptionStream"], Protocol):
    def add_listener(self, listener: Callable[[_TranscriptEvent], None]) -> None: ...
    def start(self) -> None: ...
    def add_audio(self, audio_data: list[float], sample_rate: int = 16000) -> None: ...
    def stop(self) -> object: ...


class _Transcriber(AbstractContextManager["_Transcriber"], Protocol):
    def create_stream(self) -> _TranscriptionStream: ...


class _WakeWordModel(Protocol):
    def predict(self, x: NDArray[np.int16]) -> Mapping[str, float]: ...
    def reset(self) -> None: ...


def strip_wake_residue(text: str) -> str:
    cleaned = text.strip()
    while (updated := _WAKE_RESIDUE_RE.sub("", cleaned, count=1).strip()) != cleaned:
        cleaned = updated
    return cleaned


def is_follow_up_speech(
    rms: float, duration_s: float, text: str, *, rms_threshold: float, min_duration_s: float
) -> bool:
    if rms < rms_threshold or duration_s < min_duration_s:
        return False
    words = _WORD_RE.findall(text.lower())
    if not words:
        return False
    if " ".join(words) in _FOLLOW_UP_EXEMPTIONS:
        return True
    return not (len(words) <= 2 and all(w in _FOLLOW_UP_FILLERS for w in words))


def _open_transcriber(cfg: AppConfig) -> _Transcriber:
    import moonshine_voice  # type: ignore[import-untyped]

    arch_req = getattr(moonshine_voice.ModelArch, cfg.stt.model_arch)
    model_path, arch = moonshine_voice.get_model_for_language(cfg.stt.language, arch_req)
    return cast(_Transcriber, moonshine_voice.Transcriber(
        model_path, model_arch=arch, update_interval=cfg.stt.update_interval
    ))


def _open_oww(cfg: AppConfig) -> _WakeWordModel:
    import openwakeword  # type: ignore[import-untyped]

    paths = [e.model_path for e in cfg.wake_words.entries]
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing wake-word model: {path}")
    d = Path(cfg.wake_words.models_dir)
    extra = {k: str(p) for k, fn in (
        ("melspec_model_path", "melspectrogram.onnx"),
        ("embedding_model_path", "embedding_model.onnx"),
    ) if (p := d / fn).is_file()}
    return cast(_WakeWordModel, openwakeword.Model(
        wakeword_models=paths, inference_framework="onnx", **extra
    ))


@dataclass(frozen=True, slots=True)
class _LineRecord:
    text: str
    duration_s: float
    rms: float
    completed_at: float


def _array_rms(samples: NDArray[np.float32]) -> float:
    return math.sqrt(float(np.dot(samples, samples)) / samples.size) if samples.size > 0 else 0.0


class _StreamTracker:
    def __init__(self, sample_rate: int = 16000) -> None:
        self._sr = sample_rate
        self.started_at: float | None = None
        self.saw_line_started = False
        self.latest_text = ""
        self.completed: list[_LineRecord] = []
        self.events: list[str] = []
        self.error: Exception | None = None
        self.peak_rms = 0.0
        self._chunks: list[NDArray[np.float32]] = []

    def note_chunk(self, chunk: NDArray[np.float32]) -> None:
        self._chunks.append(chunk)
        self.peak_rms = max(self.peak_rms, _array_rms(chunk))

    def _line_rms(self, line: _TranscriptLine) -> float:
        if line.audio_data:
            return _array_rms(np.asarray(line.audio_data, dtype=np.float32))
        if not self._chunks:
            return 0.0
        buf = np.concatenate(self._chunks)
        lo = max(0, round(line.start_time * self._sr))
        hi = min(buf.size, max(lo, round((line.start_time + line.duration) * self._sr)))
        return _array_rms(buf[lo:hi])

    def handle_event(self, event: _TranscriptEvent) -> None:
        now = time.perf_counter()
        kind = type(event).__name__
        if kind == "Error":
            err = getattr(event, "error", None)
            if isinstance(err, Exception):
                self.error = err
            self.events.append(f"Error:{err!r}")
        elif kind == "LineStarted":
            self.saw_line_started = True
            if self.started_at is None:
                self.started_at = now
            self.events.append(kind)
        elif kind in ("LineTextChanged", "LineCompleted") and event.line is not None:
            line = event.line
            self.latest_text = str(line.text)
            self.events.append(f"{kind}:{self.latest_text!r}")
            if kind == "LineCompleted":
                rec = _LineRecord(self.latest_text, float(line.duration), self._line_rms(line), now)
                self.completed.append(rec)

    def full_text(self) -> str:
        return " ".join(r.text for r in self.completed).strip() or self.latest_text.strip()

    def final_ms(self, t0: float) -> float:
        end = self.completed[-1].completed_at if self.completed else time.perf_counter()
        return (end - t0) * 1000.0


def _stream_chunks(
    transcriber: _Transcriber, chunks: Iterable[NDArray[np.float32]], sample_rate: int, *,
    pre_chunks: Sequence[NDArray[np.int16]] = (), stop_first: bool = True,
    wake_check_s: float | None = None,
) -> tuple[_StreamTracker, float]:
    tracker = _StreamTracker(sample_rate)
    with transcriber.create_stream() as stream:
        stream.add_listener(tracker.handle_event)
        stream.start()
        for pre in pre_chunks:
            pre_f32 = pre.astype(np.float32) / 32768.0
            tracker.note_chunk(pre_f32)
            stream.add_audio(pre_f32.tolist(), sample_rate)
        live_t0 = time.perf_counter()
        for chunk in chunks:
            tracker.note_chunk(chunk)
            stream.add_audio(chunk.tolist(), sample_rate)
            if stop_first and tracker.completed:
                break
            if (wake_check_s is not None and not tracker.saw_line_started
                    and time.perf_counter() - live_t0 > wake_check_s):
                break
        stream.stop()
    if tracker.error is not None:
        raise tracker.error
    return tracker, live_t0


def _live_chunks(
    in_stream: audio_io.AudioStream, cfg: AppConfig, max_s: float
) -> Iterator[NDArray[np.float32]]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < max_s:
        raw = in_stream.read(cfg.audio.chunk_samples, exception_on_overflow=False)
        ch = audio_io.extract_channel_s16(raw, cfg.audio.channels, cfg.audio.capture_channel)
        yield ch.astype(np.float32) / 32768.0


def _run_wav_replay(
    transcriber: _Transcriber, wav_path: Path, cfg: AppConfig, realtime: bool
) -> int:
    samples, sr = audio_io.load_wav_mono_f32(wav_path)
    if sr != cfg.audio.sample_rate:
        raise ValueError(f"{wav_path} must be {cfg.audio.sample_rate} Hz, got {sr} Hz")
    def _wav_chunks() -> Iterator[NDArray[np.float32]]:
        for i in range(0, samples.size, cfg.audio.chunk_samples):
            chunk = samples[i : i + cfg.audio.chunk_samples]
            yield chunk
            if realtime:
                time.sleep(chunk.size / sr)
    tracker, t0 = _stream_chunks(transcriber, _wav_chunks(), sr, stop_first=False)
    vm_rss, rss_anon = read_memory_mb()
    soc_temp = read_soc_temp_c()
    temp_s = f"{soc_temp:.1f} C" if soc_temp is not None else "n/a"
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"WAV={wav_path} audio={samples.size / sr:.2f}s elapsed={elapsed_ms:.1f}ms\n"
          f"Events ({len(tracker.events)}): {', '.join(tracker.events)}\n"
          f"Transcript: {tracker.full_text()!r}\n"
          f"VmRSS={vm_rss:.1f} MB | RssAnon={rss_anon:.1f} MB | SoC={temp_s}")
    return 0


def _run_one_breath(
    transcriber: _Transcriber, in_stream: audio_io.AudioStream, cfg: AppConfig,
    pre_ms: int, trials: int,
) -> int:
    oww = _open_oww(cfg)
    pre_len = max(0, round(pre_ms / (cfg.audio.chunk_samples * 1000 / cfg.audio.sample_rate)))
    ring: deque[NDArray[np.int16]] = deque(maxlen=pre_len)
    print(f"Listening Ch{cfg.audio.capture_channel} ({trials} trials, pre_buffer={pre_ms} ms)...")
    for trial in range(1, trials + 1):
        ring.clear()
        while True:
            raw = in_stream.read(cfg.audio.chunk_samples, exception_on_overflow=False)
            ch = audio_io.extract_channel_s16(raw, cfg.audio.channels, cfg.audio.capture_channel)
            if pre_len > 0:
                ring.append(ch)
            scores = oww.predict(ch)
            hits = [
                (e, s) for e in cfg.wake_words.entries
                if (s := float(scores.get(Path(e.model_path).stem, 0.0))) >= e.threshold
            ]
            if hits:
                winner, score = max(hits, key=lambda item: item[1])
                oww.reset()
                break
        tracker, t0 = _stream_chunks(
            transcriber, _live_chunks(in_stream, cfg, cfg.stt.max_utterance_seconds),
            cfg.audio.sample_rate, pre_chunks=tuple(ring),
            wake_check_s=cfg.audio.wake_speech_check_seconds,
        )
        raw_text = tracker.full_text()
        start_ms = (
            max(0.0, (tracker.started_at - t0) * 1000.0)
            if tracker.started_at is not None
            else None
        )
        within = start_ms is not None and start_ms <= cfg.audio.wake_speech_check_seconds * 1000.0
        start_s = f"{start_ms:.0f}" if start_ms is not None else "n/a"
        print(f"[{trial}/{trials}] wake={winner.name}({score:.2f}) check_ok={within} "
              f"start_ms={start_s} final_ms={tracker.final_ms(t0):.0f} "
              f"raw={raw_text!r} stripped={strip_wake_residue(raw_text)!r}")
    return 0


def _run_echo_guard(
    transcriber: _Transcriber, pa: audio_io.AudioHost, dev_idx: int,
    in_stream: audio_io.AudioStream, cfg: AppConfig, clip_wav: Path,
) -> int:
    clip_f32, src_rate = audio_io.load_wav_mono_f32(clip_wav)
    done = threading.Event()
    play_err: list[Exception] = []
    with audio_io.open_audio_stream(
        pa, dev_idx, cfg.audio.sample_rate, cfg.audio.channels, is_input=False
    ) as out_stream:
        def _play() -> None:
            try:
                for pcm in audio_io.resample_stream_to_stereo_s16(
                    (clip_f32,), src_rate, cfg.audio.sample_rate, cfg.audio.drain_silence_ms
                ):
                    out_stream.write(pcm)
                out_stream.stop_stream()
            except Exception as exc:
                play_err.append(exc)
            finally:
                done.set()
        player = threading.Thread(target=_play, name="echo-guard-play")
        player.start()
        try:
            while not done.is_set():
                in_stream.read(cfg.audio.chunk_samples, exception_on_overflow=False)
        finally:
            player.join()
    if play_err:
        raise play_err[0]
    while in_stream.get_read_available() >= cfg.audio.chunk_samples:
        in_stream.read(cfg.audio.chunk_samples, exception_on_overflow=False)
    tracker, _ = _stream_chunks(
        transcriber, _live_chunks(in_stream, cfg, 3.0), cfg.audio.sample_rate, stop_first=False
    )
    echo_text = tracker.full_text()
    failed = (
        tracker.saw_line_started or bool(echo_text)
        or tracker.peak_rms >= cfg.stt.follow_up_rms_threshold
    )
    status = "FAIL" if failed else "PASS"
    print(f"Echo-guard ({cfg.audio.drain_silence_ms}ms drain + 3.0s): {status} "
          f"started={tracker.saw_line_started} peak_rms={tracker.peak_rms:.4f} text={echo_text!r}")
    return 1 if failed else 0


def _run_noise_guard(
    transcriber: _Transcriber, in_stream: audio_io.AudioStream, cfg: AppConfig
) -> int:
    print(f"Noise-guard Ch{cfg.audio.capture_channel} for {cfg.audio.follow_up_seconds:.1f}s...")
    tracker, _ = _stream_chunks(
        transcriber, _live_chunks(in_stream, cfg, cfg.audio.follow_up_seconds),
        cfg.audio.sample_rate, stop_first=False,
    )
    for rec in tracker.completed:
        ok = is_follow_up_speech(
            rec.rms, rec.duration_s, rec.text,
            rms_threshold=cfg.stt.follow_up_rms_threshold,
            min_duration_s=cfg.stt.follow_up_min_duration_seconds,
        )
        verdict = "ACCEPT" if ok else "REJECT"
        print(f"[{verdict}] rms={rec.rms:.4f} dur={rec.duration_s:.2f}s text={rec.text!r}")
    if not tracker.completed:
        print("No completed utterances detected.")
    return 0


def _run_quebec(transcriber: _Transcriber, in_stream: audio_io.AudioStream, cfg: AppConfig) -> int:
    hits = 0
    for keyword in QUEBEC_KEYWORDS:
        in_stream.stop_stream()
        input(f"Press Enter, then say a phrase containing {keyword!r}...")
        in_stream.start_stream()
        tracker, t0 = _stream_chunks(
            transcriber, _live_chunks(in_stream, cfg, cfg.stt.max_utterance_seconds),
            cfg.audio.sample_rate,
        )
        text = tracker.full_text()
        matched = keyword.lower() in text.lower()
        hits += int(matched)
        tag = "HIT " if matched else "MISS"
        print(f"  {tag} {keyword!r} {tracker.final_ms(t0):.0f}ms {text!r}")
    print(f"Quebec hit rate: {hits}/{len(QUEBEC_KEYWORDS)} ({hits / len(QUEBEC_KEYWORDS):.0%})")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="Phase 1 Moonshine v2 Small STT benchmark")
    parser.add_argument("--mode", choices=("one-breath", "echo-guard", "noise-guard", "quebec"))
    parser.add_argument("--pre-buffer-ms", type=int, default=cfg.audio.pre_trigger_buffer_ms)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--clip-wav", type=Path, default=None)
    parser.add_argument("--wav-file", type=Path, default=None)
    parser.add_argument("--realtime", action="store_true")
    args = parser.parse_args(argv)
    if args.wav_file is None and args.mode is None:
        parser.error("specify --mode or --wav-file")
    if args.mode == "echo-guard" and args.clip_wav is None:
        parser.error("--clip-wav is required for --mode echo-guard "
                     "(use a spoken WAV from benchmarks/bench_tts.py --save-wavs)")
    if args.pre_buffer_ms < 0 or args.trials <= 0:
        raise ValueError("--pre-buffer-ms must be >= 0 and --trials must be > 0")
    with _open_transcriber(cfg) as transcriber:
        if args.wav_file is not None:
            return _run_wav_replay(transcriber, args.wav_file, cfg, args.realtime)
        with audio_io.open_pyaudio() as pa:
            dev_idx = audio_io.find_device_index(
                pa, cfg.audio.device_name_match,
                require_input=True, require_output=(args.mode == "echo-guard"),
            )
            with audio_io.open_audio_stream(
                pa, dev_idx, cfg.audio.sample_rate, cfg.audio.channels,
                is_input=True, chunk_samples=cfg.audio.chunk_samples,
            ) as in_stream:
                if args.mode == "one-breath":
                    return _run_one_breath(
                        transcriber, in_stream, cfg, args.pre_buffer_ms, args.trials
                    )
                if args.mode == "echo-guard":
                    assert args.clip_wav is not None
                    return _run_echo_guard(transcriber, pa, dev_idx, in_stream, cfg, args.clip_wav)
                if args.mode == "noise-guard":
                    return _run_noise_guard(transcriber, in_stream, cfg)
                return _run_quebec(transcriber, in_stream, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
