from __future__ import annotations

import argparse
import sys
import threading
import time
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio import pcm
from audio.stt import (
    MoonshineSTT,
    StreamTracker,
    TranscriberProtocol,
    is_follow_up_speech,
    strip_wake_residue,
)
from audio.wake_word import WakeWordDetector
from benchmarks._common import read_memory_mb, read_soc_temp_c
from core.config import AppConfig, load_config

QUEBEC_KEYWORDS = (
    "Blainville", "Montreal Biodome", "Quebec City", "Boulevard Saint-Laurent",
    "Laval", "Chantal", "Olivia",
)


def _stream_chunks(
    transcriber: TranscriberProtocol, chunks: Iterable[NDArray[np.float32]], sample_rate: int, *,
    pre_chunks: Sequence[NDArray[np.int16]] = (), stop_first: bool = True,
    wake_check_s: float | None = None,
) -> tuple[StreamTracker, float]:
    tracker = StreamTracker(sample_rate)
    with transcriber.create_stream() as stream:
        stream.add_listener(tracker.handle_event)
        stream.start()
        for pre in pre_chunks:
            pre_f32 = pre.astype(np.float32) / 32768.0
            tracker.on_audio_chunk(pre_f32)
            stream.add_audio(pre_f32.tolist(), sample_rate)
        live_t0 = time.perf_counter()
        for chunk in chunks:
            tracker.on_audio_chunk(chunk)
            stream.add_audio(chunk.tolist(), sample_rate)
            if stop_first and tracker.records:
                break
            if (wake_check_s is not None and not tracker.saw_line_started
                    and time.perf_counter() - live_t0 > wake_check_s):
                break
        stream.stop()
    tracker.raise_if_error()
    return tracker, live_t0


def _live_chunks(
    in_stream: pcm.AudioStream, cfg: AppConfig, max_s: float
) -> Iterator[NDArray[np.float32]]:
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < max_s:
        raw = in_stream.read(cfg.audio.chunk_samples, exception_on_overflow=False)
        ch = pcm.extract_channel_s16(raw, cfg.audio.channels, cfg.audio.capture_channel)
        yield ch.astype(np.float32) / 32768.0


def _run_wav_replay(
    transcriber: TranscriberProtocol, wav_path: Path, cfg: AppConfig, realtime: bool
) -> int:
    samples, sr = pcm.load_wav_mono_f32(wav_path)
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
    transcriber: TranscriberProtocol, in_stream: pcm.AudioStream, cfg: AppConfig,
    pre_ms: int, trials: int,
) -> int:
    detector = WakeWordDetector(cfg.wake_words)
    pre_len = max(0, round(pre_ms / (cfg.audio.chunk_samples * 1000 / cfg.audio.sample_rate)))
    ring: deque[NDArray[np.int16]] = deque(maxlen=pre_len)
    print(f"Listening Ch{cfg.audio.capture_channel} ({trials} trials, pre_buffer={pre_ms} ms)...")
    for trial in range(1, trials + 1):
        ring.clear()
        while True:
            raw = in_stream.read(cfg.audio.chunk_samples, exception_on_overflow=False)
            ch = pcm.extract_channel_s16(raw, cfg.audio.channels, cfg.audio.capture_channel)
            if pre_len > 0:
                ring.append(ch)
            hit = detector.detect(ch)
            if hit is not None:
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
        print(f"[{trial}/{trials}] wake={hit.entry.name}({hit.score:.2f}) check_ok={within} "
              f"start_ms={start_s} final_ms={tracker.final_ms(t0):.0f} "
              f"raw={raw_text!r} stripped={strip_wake_residue(raw_text)!r}")
        # Reset after STT so OWW's ~4s reset does not stall live one-breath speech
        if trial < trials:
            detector.reset()
            while in_stream.get_read_available() >= cfg.audio.chunk_samples:
                in_stream.read(cfg.audio.chunk_samples, exception_on_overflow=False)
    return 0


def _run_echo_guard(
    transcriber: TranscriberProtocol, pa: pcm.AudioHost, dev_idx: int,
    in_stream: pcm.AudioStream, cfg: AppConfig, clip_wav: Path,
) -> int:
    clip_f32, src_rate = pcm.load_wav_mono_f32(clip_wav)
    done = threading.Event()
    play_err: list[Exception] = []
    with pcm.open_audio_stream(
        pa, dev_idx, cfg.audio.sample_rate, cfg.audio.channels, is_input=False
    ) as out_stream:

        def _play() -> None:
            try:
                for buf in pcm.resample_stream_to_stereo_s16(
                    (clip_f32,), src_rate, cfg.audio.sample_rate, cfg.audio.drain_silence_ms
                ):
                    out_stream.write(buf)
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
        # Keep playback stream open across STT listen to match AudioOutputArbitrator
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
    transcriber: TranscriberProtocol, in_stream: pcm.AudioStream, cfg: AppConfig
) -> int:
    print(f"Noise-guard Ch{cfg.audio.capture_channel} for {cfg.audio.follow_up_seconds:.1f}s...")
    tracker, _ = _stream_chunks(
        transcriber, _live_chunks(in_stream, cfg, cfg.audio.follow_up_seconds),
        cfg.audio.sample_rate, stop_first=False,
    )
    for rec in tracker.records:
        ok = is_follow_up_speech(
            rec.rms, rec.duration_s, rec.text,
            rms_threshold=cfg.stt.follow_up_rms_threshold,
            min_duration_s=cfg.stt.follow_up_min_duration_seconds,
        )
        verdict = "ACCEPT" if ok else "REJECT"
        print(f"[{verdict}] rms={rec.rms:.4f} dur={rec.duration_s:.2f}s text={rec.text!r}")
    if not tracker.records:
        print("No completed utterances detected.")
    return 0


def _run_quebec(
    transcriber: TranscriberProtocol, in_stream: pcm.AudioStream, cfg: AppConfig
) -> int:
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
    with MoonshineSTT(cfg.stt) as transcriber:
        if args.wav_file is not None:
            return _run_wav_replay(transcriber, args.wav_file, cfg, args.realtime)
        with pcm.open_pyaudio() as pa:
            dev_idx = pcm.find_device_index(
                pa, cfg.audio.device_name_match,
                require_input=True, require_output=(args.mode == "echo-guard"),
            )
            with pcm.open_audio_stream(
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
