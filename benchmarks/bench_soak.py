from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from collections.abc import AsyncIterator, Callable, Sequence
from contextlib import ExitStack, aclosing, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from dotenv import load_dotenv

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from benchmarks._common import read_memory_mb
from core.config import Tone, load_addresses, load_config, load_prompts
from core.engine import BackendMode, TurnOutput
from core.llm_client import OnTokenCallback
from core.reporting import load_jsonl_errors
from core.telemetry import PiHealth, TurnSource, read_pi_health
from main import anchor_config_paths, build_runtime

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from audio.tts import TTSEngine
    from audio.wake_word import WakeWordDetector

_REPO_ROOT = Path(__file__).resolve().parent.parent
_BACKENDS: dict[str, BackendMode] = {"hybrid": "hybrid", "local": "local", "gemini": "gemini"}
_FAILURE_NOTICES: tuple[str, ...] = (
    "My local brain is unreachable right now.",
    "Gemini is unreachable right now.",
    "I completed the action, but I hit a snag finishing my reply.",
    "I ran out of time thinking about that.",
    "Sorry, I could not finish that request.",
    "My memory is full for this chat",
)
SOAK_PROMPTS: tuple[tuple[Tone, str], ...] = (
    ("neutral", "What time is it right now?"),
    ("neutral", "Set a pasta timer for 8 minutes."),
    ("neutral", "What timers do I have running?"),
    ("neutral", "Cancel the pasta timer."),
    ("neutral", "What is 18 percent of 245?"),
    ("neutral", "Explain in two short sentences why winter tires grip better in the cold."),
    ("neutral", "Give me one quick tip for storing them in summer."),
    ("sassy", "Should I skip the gym today and eat pizza instead?"),
    (
        "neutral",
        "Think carefully: if a train leaves at 2:15 PM for 95 minutes, when does it arrive?",
    ),
    ("sassy", "Give me a short one-liner to wrap up our chat."),
)


class SoakEngineProtocol(Protocol):
    async def handle_text(
        self,
        text: str,
        *,
        session_id: str = "local",
        tone: Tone = "neutral",
        source: TurnSource = "console",
        backend_override: BackendMode = "hybrid",
        on_token: OnTokenCallback | None = None,
        tts_ttfa_fn: Callable[[], float | None] | None = None,
    ) -> TurnOutput: ...


@dataclass(frozen=True, slots=True)
class SoakArgs:
    turns: int
    llama_pid: int | None
    skip_voice_models: bool
    backend: BackendMode
    dev: bool


@dataclass(frozen=True, slots=True)
class TurnMetrics:
    turn: int
    ok: bool
    ttft_ms: float | None
    llm_ms: float | None
    tts_ms: float | None
    total_ms: float
    py_rss_mb: float
    llama_rss_mb: float | None
    llama_anon_mb: float | None
    mem_avail_mb: float | None
    soc_temp_c: float | None
    throttled_flags: str | None


class _TimingTTSEngine:
    def __init__(self, inner: TTSEngine) -> None:
        self._inner = inner
        self.sample_rate: int = inner.sample_rate
        self.elapsed_ms: float = 0.0

    def reset_ms(self) -> None:
        self.elapsed_ms = 0.0

    def synthesize(
        self,
        text: str,
        tone: Tone,
        on_chunk: Callable[[NDArray[np.float32]], None] | None = None,
    ) -> NDArray[np.float32]:
        t0 = time.perf_counter()
        try:
            return self._inner.synthesize(text, tone, on_chunk=on_chunk)
        finally:
            self.elapsed_ms += (time.perf_counter() - t0) * 1000.0

    def warmup(self, text: str = "Ready.") -> None:
        self._inner.warmup(text)


class _TurnTtsStream:
    def __init__(
        self,
        tts: _TimingTTSEngine,
        tone: Tone,
        *,
        max_clause_chars: int,
        start_t: float,
    ) -> None:
        self._tts = tts
        self._tone = tone
        self._max_clause_chars = max_clause_chars
        self._start_t = start_t
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()
        self._has_tokens = False
        self._first_chunk_t: float | None = None
        self._task: asyncio.Task[int] | None = None

    def start(self) -> None:
        self._tts.reset_ms()
        self._task = asyncio.create_task(self._drain())

    def on_token(self, tok: str) -> None:
        if tok:
            if tok.strip():
                self._has_tokens = True
            self._queue.put_nowait(tok)

    def ttfa_ms(self) -> float | None:
        if self._first_chunk_t is None:
            return None
        return max(0.0, (self._first_chunk_t - self._start_t) * 1000.0)

    async def _iter_tokens(self) -> AsyncIterator[str]:
        while (token := await self._queue.get()) is not None:
            yield token

    async def _drain(self) -> int:
        from audio.tts import stream_tts_chunks

        samples = 0
        async with aclosing(
            stream_tts_chunks(
                self._iter_tokens(),
                self._tts,
                self._tone,
                max_clause_chars=self._max_clause_chars,
            )
        ) as chunks:
            async for chunk in chunks:
                if chunk.size > 0:
                    if self._first_chunk_t is None:
                        self._first_chunk_t = time.perf_counter()
                    samples += int(chunk.size)
        return samples

    async def finish(self, fallback_text: str) -> tuple[int, float]:
        if self._task is None:
            raise RuntimeError("TTS stream was not started.")
        if not self._has_tokens and fallback_text.strip():
            self._queue.put_nowait(fallback_text)
        self._queue.put_nowait(None)
        samples = await self._task
        return samples, self._tts.elapsed_ms

    async def abort(self) -> None:
        if self._task is None:
            return
        if not self._task.done():
            self._task.cancel()
            with suppress(asyncio.CancelledError):
                await self._task
        elif not self._task.cancelled():
            # Retrieve any finished task exception so it never masks a handle_text failure.
            self._task.exception()


def parse_args(argv: Sequence[str] | None = None) -> SoakArgs:
    p = argparse.ArgumentParser(description="Pi 5 2-process co-tenancy soak benchmark")
    p.add_argument("--turns", type=int, default=10, help="Number of turns (default 10)")
    p.add_argument("--llama-pid", type=int, default=None, help="llama-server PID (auto if omitted)")
    p.add_argument("--skip-voice-models", action="store_true", help="Text-only soak (no voice RAM)")
    p.add_argument("--backend", choices=tuple(_BACKENDS), default="local")
    p.add_argument("--dev", action=argparse.BooleanOptionalAction, default=True)
    ns = p.parse_args(list(argv) if argv is not None else None)
    if ns.turns < 1:
        p.error("--turns must be >= 1.")
    if ns.llama_pid is not None and ns.llama_pid <= 0:
        p.error("--llama-pid must be > 0.")
    return SoakArgs(
        turns=int(ns.turns),
        llama_pid=int(ns.llama_pid) if ns.llama_pid is not None else None,
        skip_voice_models=bool(ns.skip_voice_models),
        backend=_BACKENDS[str(ns.backend)],
        dev=bool(ns.dev),
    )


def find_llama_server_pid(proc_root: Path = Path("/proc")) -> int | None:
    try:
        pids = sorted(
            int(p.name) for p in proc_root.iterdir() if p.name.isascii() and p.name.isdigit()
        )
    except OSError:
        return None
    for pid in pids:
        proc_dir = proc_root / str(pid)
        try:
            if (proc_dir / "comm").read_text(encoding="utf-8").strip() == "llama-server":
                return pid
            arg0 = (proc_dir / "cmdline").read_bytes().split(b"\x00", 1)[0]
            if arg0 and Path(arg0.decode("utf-8", errors="ignore")).name == "llama-server":
                return pid
        except OSError:
            continue
    return None


def _read_llama_memory_mb(pid: int | None) -> tuple[float | None, float | None]:
    if pid is None:
        return (None, None)
    vm_rss, rss_anon = read_memory_mb(pid)
    return (vm_rss, rss_anon) if vm_rss > 0.0 else (None, None)


def read_mem_available_mb(meminfo_path: Path = Path("/proc/meminfo")) -> float | None:
    try:
        lines = meminfo_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("MemAvailable:") and len(parts := line.split()) >= 2:
            try:
                return round(float(parts[1]) / 1024.0, 1)
            except ValueError:
                return None
    return None


def is_throttle_alarm(flags: str | None) -> bool:
    if flags is None:
        return False
    cleaned = flags.strip()
    if cleaned.lower().startswith("throttled="):
        cleaned = cleaned[len("throttled=") :].strip()
    if not cleaned:
        return False
    try:
        return int(cleaned, 16) != 0
    except ValueError:
        return True


async def _run_turn(
    engine: SoakEngineProtocol,
    tone: Tone,
    prompt_text: str,
    *,
    turn_idx: int,
    backend: BackendMode,
    tts: _TimingTTSEngine | None,
    max_clause_chars: int,
    llama_pid: int | None,
    health_fn: Callable[[], PiHealth] = read_pi_health,
    error_count_fn: Callable[[], int] | None = None,
) -> TurnMetrics:
    start_t = time.perf_counter()
    errors_before = error_count_fn() if error_count_fn is not None else 0
    stream = (
        _TurnTtsStream(tts, tone, max_clause_chars=max_clause_chars, start_t=start_t)
        if tts is not None
        else None
    )
    if stream is not None:
        stream.start()
    try:
        out = await engine.handle_text(
            prompt_text,
            session_id="soak",
            tone=tone,
            source="voice",
            backend_override=backend,
            on_token=stream.on_token if stream is not None else None,
            tts_ttfa_fn=stream.ttfa_ms if stream is not None else None,
        )
        tts_samples, tts_ms = await stream.finish(out.text) if stream is not None else (0, None)
    except BaseException:
        if stream is not None:
            await stream.abort()
        raise

    health = health_fn()
    py_rss_mb = health.rss_mb if health.rss_mb is not None else read_memory_mb()[0]
    llama_rss, llama_anon = _read_llama_memory_mb(llama_pid)
    errors_after = error_count_fn() if error_count_fn is not None else errors_before
    has_failure_notice = any(notice in out.text for notice in _FAILURE_NOTICES)
    ok = (
        not out.stopped
        and bool(out.text.strip())
        and not has_failure_notice
        and errors_after == errors_before
        and out.telemetry.completion_tokens > 0
        and out.telemetry.ttft_ms is not None
        and (tts is None or tts_samples > 0)
        and (llama_pid is None or llama_rss is not None)
    )
    return TurnMetrics(
        turn=turn_idx,
        ok=ok,
        ttft_ms=out.telemetry.ttft_ms,
        llm_ms=out.telemetry.llm_ms,
        tts_ms=tts_ms,
        total_ms=(time.perf_counter() - start_t) * 1000.0,
        py_rss_mb=py_rss_mb,
        llama_rss_mb=llama_rss,
        llama_anon_mb=llama_anon,
        mem_avail_mb=read_mem_available_mb(),
        soc_temp_c=health.soc_temp_c,
        throttled_flags=health.throttled_flags,
    )


def _fmt(val: float | None, unit: str = "", digits: int = 0) -> str:
    return "-" if val is None else f"{val:.{digits}f}{unit}"


def _med_max(vals: Sequence[float]) -> str:
    return f"med={statistics.median(vals):.0f}ms max={max(vals):.0f}ms" if vals else "-"


def _format_summary(results: Sequence[TurnMetrics], llama_pid: int | None) -> tuple[str, bool]:
    if not results:
        return "\n=== Soak Summary (0/0 passed) ===", False
    ok_n = sum(1 for r in results if r.ok)
    alarms = [
        r.throttled_flags
        for r in results
        if r.throttled_flags is not None and is_throttle_alarm(r.throttled_flags)
    ]
    py = [r.py_rss_mb for r in results]
    ll_rss = [r.llama_rss_mb for r in results if r.llama_rss_mb is not None]
    ll_anon = [r.llama_anon_mb for r in results if r.llama_anon_mb is not None]
    mem_av = [r.mem_avail_mb for r in results if r.mem_avail_mb is not None]
    temps = [r.soc_temp_c for r in results if r.soc_temp_c is not None]
    lines = [
        f"\n=== Soak Summary ({ok_n}/{len(results)} passed) ===",
        f"TTFT         : {_med_max([r.ttft_ms for r in results if r.ttft_ms is not None])}",
        f"LLM          : {_med_max([r.llm_ms for r in results if r.llm_ms is not None])}",
        f"TTS          : {_med_max([r.tts_ms for r in results if r.tts_ms is not None])}",
        f"Total        : {_med_max([r.total_ms for r in results])}",
        f"Python RSS   : t1={py[0]:.1f}M tN={py[-1]:.1f}M "
        f"peak={max(py):.1f}M delta={py[-1] - py[0]:+.1f}M",
    ]
    if llama_pid is not None and ll_rss and ll_anon:
        lines.append(
            f"llama-server : pid={llama_pid} VmRSS t1={ll_rss[0]:.1f}M tN={ll_rss[-1]:.1f}M "
            f"peak={max(ll_rss):.1f}M delta={ll_rss[-1] - ll_rss[0]:+.1f}M "
            f"RssAnon={ll_anon[-1]:.1f}M"
        )
    if mem_av:
        lines.append(f"MemAvailable : min={min(mem_av):.1f}M tN={mem_av[-1]:.1f}M")
    if temps:
        lines.append(f"SoC temp     : min={min(temps):.1f}C max={max(temps):.1f}C")
    lines.append(f"Throttle     : {'ALARM (' + ', '.join(alarms) + ')' if alarms else 'OK'}")
    return "\n".join(lines), (ok_n == len(results) and not alarms)


async def run_soak(
    engine: SoakEngineProtocol,
    *,
    turns: int,
    backend: BackendMode,
    tts: TTSEngine | None,
    max_clause_chars: int,
    llama_pid: int | None,
    prompts: Sequence[tuple[Tone, str]] = SOAK_PROMPTS,
    health_fn: Callable[[], PiHealth] = read_pi_health,
    error_count_fn: Callable[[], int] | None = None,
) -> tuple[list[TurnMetrics], bool]:
    timed_tts = _TimingTTSEngine(tts) if tts is not None else None
    results: list[TurnMetrics] = []
    print(
        f"{'#':>2} {'OK':<2} {'TTFT':>7} {'LLM':>7} {'TTS':>7} {'Total':>7} "
        f"{'PyRSS':>7} {'LlRSS':>7} {'LlAnon':>7} {'MemAv':>7} {'Temp':>6} {'Thr':<5}"
    )
    for idx in range(1, turns + 1):
        tone, text = prompts[(idx - 1) % len(prompts)]
        m = await _run_turn(
            engine,
            tone,
            text,
            turn_idx=idx,
            backend=backend,
            tts=timed_tts,
            max_clause_chars=max_clause_chars,
            llama_pid=llama_pid,
            health_fn=health_fn,
            error_count_fn=error_count_fn,
        )
        results.append(m)
        print(
            f"{m.turn:>2} {'ok' if m.ok else 'NO':<2} {_fmt(m.ttft_ms, 'ms'):>7} "
            f"{_fmt(m.llm_ms, 'ms'):>7} {_fmt(m.tts_ms, 'ms'):>7} {m.total_ms:>5.0f}ms "
            f"{m.py_rss_mb:>6.1f}M {_fmt(m.llama_rss_mb, 'M', 1):>7} "
            f"{_fmt(m.llama_anon_mb, 'M', 1):>7} {_fmt(m.mem_avail_mb, 'M', 0):>7} "
            f"{_fmt(m.soc_temp_c, 'C', 1):>6} {(m.throttled_flags or '-'):<5}"
        )
    summary, passed = _format_summary(results, llama_pid)
    print(summary)
    return results, passed


async def _run_cli(args: SoakArgs) -> int:
    load_dotenv(_REPO_ROOT / ".env", override=False)
    cfg = anchor_config_paths(load_config(_REPO_ROOT / "config/settings.yaml"))
    prompts = load_prompts(_REPO_ROOT / "config/prompts.yaml")
    addresses = load_addresses(cfg.addresses)
    llama_pid = args.llama_pid if args.llama_pid is not None else find_llama_server_pid()
    if args.llama_pid is not None and _read_llama_memory_mb(llama_pid)[0] is None:
        print(f"ERROR: --llama-pid {llama_pid} is not a readable process.", file=sys.stderr)
        return 1

    with ExitStack() as stack:
        tts: TTSEngine | None = None
        wake_detector: WakeWordDetector | None = None
        if not args.skip_voice_models:
            # Load ONNX-backed modules first on Pi 5 to avoid libonnxruntime.so symbol collisions.
            from audio.stt import MoonshineSTT
            from audio.tts import DEFAULT_KOKORO_DIR, create_tts_engine
            from audio.wake_word import WakeWordDetector

            stack.enter_context(MoonshineSTT(cfg.stt))
            kokoro_dir = _REPO_ROOT / DEFAULT_KOKORO_DIR if cfg.tts.engine == "kokoro" else None
            tts = create_tts_engine(cfg.tts, kokoro_dir=kokoro_dir)
            wake_detector = WakeWordDetector(cfg.wake_words)
            await asyncio.to_thread(tts.warmup)

        async with build_runtime(cfg, prompts, addresses, dev=args.dev) as rt:
            prefix_tok = await rt.engine.warmup_prefix_tokens()
            if prefix_tok is None and args.backend != "gemini":
                print(f"ERROR: llama-server unreachable at {cfg.llm.base_url}", file=sys.stderr)
                return 1
            tmpfs_dir = Path(cfg.telemetry.tmpfs_dir)

            def _error_count() -> int:
                return len(load_jsonl_errors(rt.telemetry.errors_log_path, tmpfs_dir=tmpfs_dir))

            print(
                f"Soak: turns={args.turns} backend={args.backend} dev={args.dev} "
                f"voice={not args.skip_voice_models} llama_pid={llama_pid} prefix={prefix_tok}"
            )
            _, passed = await run_soak(
                rt.engine,
                turns=args.turns,
                backend=args.backend,
                tts=tts,
                max_clause_chars=cfg.tts.max_clause_chars,
                llama_pid=llama_pid,
                error_count_fn=_error_count,
            )
            # Keep openWakeWord ONNX sessions resident in RAM for the full soak.
            _ = wake_detector
            return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_run_cli(parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
