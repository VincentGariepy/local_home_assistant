from __future__ import annotations

import argparse
import json
import queue
import statistics
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MappingProxyType

import httpx
import numpy as np
from numpy.typing import NDArray

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio import pcm
from audio.tts import DEFAULT_KOKORO_DIR, TTSEngine, create_tts_engine
from benchmarks._common import read_memory_mb, read_soc_temp_c
from core.config import AppConfig, Tone, load_config


@dataclass(frozen=True, slots=True)
class Phrase:
    phrase_id: str
    tone: Tone
    text: str


@dataclass(frozen=True, slots=True)
class PhraseResult:
    phrase_id: str
    tone: Tone
    ttfa_ms: float
    synth_ms: float
    audio_s: float
    rtf: float


@dataclass(slots=True)
class _LlmLoadStats:
    requests: int = 0
    sse_events: int = 0
    errors: int = 0
    last_error: str | None = None


PHRASES: tuple[Phrase, ...] = (
    Phrase("greeting_neutral", "neutral", "Yeah?"),
    Phrase("greeting_sassy", "sassy", "Yeah?"),
    Phrase("weather_symbols", "neutral",
           "Currently -12°C in Blainville, feeling like -19°C with light snow."),
    Phrase("weather_words", "neutral",
           "Right now in Blainville it's minus 12 degrees Celsius, dropping to minus 18 tonight."),
    Phrase("timer_time", "neutral", "Your pasta timer is set for 10 minutes, ringing at 3:15 PM."),
    Phrase("quebec_route", "neutral",
           "Driving from Blainville to the Montreal Biodome via Autoroute 15 takes 38 minutes, "
           "or 45 minutes to Boulevard Saint-Laurent."),
    Phrase("sassy_quip", "sassy",
           "Oh sure, because checking the window yourself is way too much cardio. "
           "Grab a real coat."),
)


def _parse_pair(raw: str, label: str) -> tuple[str, str]:
    first, sep, second = raw.partition(",")
    if not sep or "," in second or not first.strip() or not second.strip():
        raise ValueError(f"{label} must be 'NEUTRAL,SASSY', got {raw!r}")
    return (first.strip(), second.strip())


@contextmanager
def _concurrent_llm(url: str | None, model: str) -> Iterator[_LlmLoadStats | None]:
    if not url:
        yield None
        return
    stats = _LlmLoadStats()
    stop = threading.Event()
    ready = threading.Event()
    endpoint = f"{url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model, "stream": True, "max_tokens": 180, "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": False}, "thinking_budget_tokens": 0,
        "messages": [{"role": "user", "content": "Explain why Quebec winters need winter tires."}],
    }
    def _worker() -> None:
        with httpx.Client(timeout=httpx.Timeout(30.0, connect=3.0)) as client:
            while not stop.is_set():
                try:
                    with client.stream("POST", endpoint, json=payload) as resp:
                        if resp.status_code >= 400:
                            resp.read()
                        resp.raise_for_status()
                        stats.requests += 1
                        for line in resp.iter_lines():
                            if not line.startswith("data:"):
                                continue
                            body = line[5:].strip()
                            if body == "[DONE]":
                                break
                            if not body:
                                continue
                            parsed: object = json.loads(body)
                            if not isinstance(parsed, dict) or parsed.get("error"):
                                raise ValueError("llama-server returned SSE error frame")
                            stats.sse_events += 1
                            ready.set()
                            if stop.is_set():
                                break
                except (httpx.HTTPError, ValueError) as exc:
                    stats.errors += 1
                    stats.last_error = str(exc)
                    ready.set()
                    break
    thread = threading.Thread(target=_worker, name="concurrent-llm", daemon=True)
    thread.start()
    try:
        if not ready.wait(timeout=15.0):
            raise RuntimeError("Concurrent LLM load timed out waiting for first SSE chunk")
        if stats.errors > 0 or stats.sse_events == 0:
            raise RuntimeError(f"Concurrent LLM load failed: {stats.last_error}")
        yield stats
    finally:
        stop.set()
        thread.join(timeout=5.0)
    if stats.errors > 0 or stats.sse_events == 0:
        raise RuntimeError(f"Concurrent LLM load failed during run: {stats.last_error}")


def _run_phrase(
    engine: TTSEngine, phrase: Phrase, *, out_stream: pcm.AudioStream | None,
    dst_rate: int, drain_ms: int, save_dir: Path | None,
) -> PhraseResult:
    play_q: queue.Queue[NDArray[np.float32] | None] | None = None
    play_err: list[Exception] = []
    player: threading.Thread | None = None
    if out_stream is not None:
        local_q: queue.Queue[NDArray[np.float32] | None] = queue.Queue()
        play_q = local_q
        def _play() -> None:
            try:
                for buf in pcm.resample_stream_to_stereo_s16(
                    iter(local_q.get, None), engine.sample_rate, dst_rate, drain_ms
                ):
                    out_stream.write(buf)
            except Exception as exc:
                play_err.append(exc)
        player = threading.Thread(target=_play, name="tts-playback")
        player.start()
    t0 = time.perf_counter()
    ttfa_ms: float | None = None
    def _on_chunk(arr: NDArray[np.float32]) -> None:
        nonlocal ttfa_ms
        if ttfa_ms is None:
            ttfa_ms = (time.perf_counter() - t0) * 1000.0
        if play_q is not None:
            play_q.put(arr)
    try:
        audio = engine.synthesize(phrase.text, phrase.tone, _on_chunk)
        synth_ms = (time.perf_counter() - t0) * 1000.0
    finally:
        if play_q is not None and player is not None:
            play_q.put(None)
            player.join()
    if play_err:
        raise play_err[0]
    if audio.size == 0:
        raise RuntimeError(f"TTS produced 0 audio samples for phrase {phrase.phrase_id!r}")
    audio_s = audio.size / engine.sample_rate
    if save_dir is not None:
        pcm.write_wav_mono_s16(save_dir / f"{phrase.phrase_id}.wav", audio, engine.sample_rate)
    final_ttfa = ttfa_ms if ttfa_ms is not None else synth_ms
    rtf = (synth_ms / 1000.0) / audio_s
    return PhraseResult(phrase.phrase_id, phrase.tone, final_ttfa, synth_ms, audio_s, rtf)


def _parse_args(argv: Sequence[str] | None, cfg: AppConfig) -> argparse.Namespace:
    default_v = f"{cfg.tts.voices['neutral']},{cfg.tts.voices['sassy']}"
    parser = argparse.ArgumentParser(description="Phase 1 TTS listen-test and RTF benchmark")
    parser.add_argument("--engine", choices=("ptts", "kokoro"), default="ptts")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--ptts-voices", default=default_v)
    parser.add_argument("--ptts-quant", default=None)
    parser.add_argument("--kokoro-dir", type=Path, default=DEFAULT_KOKORO_DIR)
    parser.add_argument("--kokoro-sids", default="0,1")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--save-wavs", type=Path, default=None)
    parser.add_argument("--concurrent-llm-url", default=None)
    parser.add_argument("--json-out", type=Path, default=None)
    return parser.parse_args(argv)


def _print_report(
    engine_name: str, threads: int, sample_rate: int, results: Sequence[PhraseResult],
    llm_stats: _LlmLoadStats | None, json_out: Path | None,
) -> None:
    vm_rss, rss_anon = read_memory_mb()
    soc_temp = read_soc_temp_c()
    p50_ttfa = statistics.median(r.ttfa_ms for r in results)
    mean_rtf = statistics.mean(r.rtf for r in results)
    print(f"Engine={engine_name} threads={threads} native_sr={sample_rate} Hz\n"
          f"{'Phrase':<18} {'Tone':<8} {'TTFA ms':>9} {'Synth ms':>10} {'Audio s':>8} {'RTF':>7}")
    for r in results:
        print(f"{r.phrase_id:<18} {r.tone:<8} {r.ttfa_ms:>9.1f} {r.synth_ms:>10.1f} "
              f"{r.audio_s:>8.2f} {r.rtf:>7.3f}")
    temp_s = f"{soc_temp:.1f} C" if soc_temp is not None else "n/a"
    print(f"p50 TTFA={p50_ttfa:.1f} ms | mean RTF={mean_rtf:.3f} | "
          f"VmRSS={vm_rss:.1f} MB | RssAnon={rss_anon:.1f} MB | SoC={temp_s}")
    if llm_stats is not None:
        print(f"Concurrent LLM: req={llm_stats.requests} events={llm_stats.sse_events} "
              f"err={llm_stats.errors}")
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        summary: dict[str, object] = {
            "engine": engine_name, "threads": threads, "native_sample_rate": sample_rate,
            "p50_ttfa_ms": round(p50_ttfa, 2), "mean_rtf": round(mean_rtf, 4),
            "vm_rss_mb": round(vm_rss, 2), "rss_anon_mb": round(rss_anon, 2),
            "soc_temp_c": soc_temp, "phrases": [asdict(r) for r in results],
            **({"concurrent_llm": asdict(llm_stats)} if llm_stats is not None else {}),
        }
        json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    cfg = load_config()
    args = _parse_args(argv, cfg)
    threads = args.threads if args.threads is not None else (
        cfg.tts.num_threads if args.engine == "ptts" else 2
    )
    if args.engine == "ptts":
        vn, vs = _parse_pair(args.ptts_voices, "--ptts-voices")
        tts_cfg = replace(
            cfg.tts, engine="ptts", num_threads=threads,
            voices=MappingProxyType({"neutral": vn, "sassy": vs}),
        )
        engine = create_tts_engine(tts_cfg, ptts_quant=args.ptts_quant)
    else:
        sn, ss = _parse_pair(args.kokoro_sids, "--kokoro-sids")
        tts_cfg = replace(
            cfg.tts, engine="kokoro", num_threads=threads,
            voices=MappingProxyType({"neutral": sn, "sassy": ss}),
        )
        engine = create_tts_engine(tts_cfg, kokoro_dir=args.kokoro_dir)
    # Un-timed warmup so lazy voice/runtime init does not skew first timed phrase
    engine.warmup()
    with ExitStack() as stack:
        llm_stats = stack.enter_context(
            _concurrent_llm(args.concurrent_llm_url, cfg.llm.model_name)
        )
        out_stream: pcm.AudioStream | None = None
        if args.play:
            pa = stack.enter_context(pcm.open_pyaudio())
            idx = pcm.find_device_index(pa, cfg.audio.device_name_match, require_output=True)
            out_stream = stack.enter_context(pcm.open_audio_stream(
                pa, idx, cfg.audio.sample_rate, cfg.audio.channels, is_input=False
            ))
        results = [
            _run_phrase(engine, ph, out_stream=out_stream, dst_rate=cfg.audio.sample_rate,
                        drain_ms=cfg.audio.drain_silence_ms, save_dir=args.save_wavs)
            for ph in PHRASES
        ]
    _print_report(args.engine, threads, engine.sample_rate, results, llm_stats, args.json_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
