from __future__ import annotations

import asyncio
import re
import threading
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterator, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np
import onnxruntime  # type: ignore[import-untyped]  # noqa: F401  # must load before sherpa_onnx
from numpy.typing import NDArray

from core.config import PromptsConfig, Tone, TonePhrases, TTSConfig

_TONES: tuple[Tone, ...] = ("neutral", "sassy")
DEFAULT_KOKORO_DIR = Path("models/tts/kokoro-int8-en-v0_19")
FillerCategory = Literal["greetings", "tier3_fillers", "tier4_fillers", "tool_fillers"]
_FILLER_CATEGORIES: tuple[FillerCategory, ...] = (
    "greetings",
    "tier3_fillers",
    "tier4_fillers",
    "tool_fillers",
)
_NOTICE_KEY_RE = re.compile(r"[a-z0-9_]+")

_MD_HEADING_RE = re.compile(r"(?m)^[ \t]*#+(?:[ \t]+|$)")
_MD_BULLET_RE = re.compile(r"(?m)^[ \t]*(?:-[ \t]+)+")
_MD_UNDERSCORE_RE = re.compile(r"(?<!\w)_+|_+(?!\w)")
_MD_STRIP_RE = re.compile(r"[*`]")
_SENTENCE_END_RE = re.compile(r"([.!?]+)([\"'\u201d\u2019)\]*`_]*)(?=\s)")
_ABBREV_TAIL_RE = re.compile(r"([A-Za-z]+(?:\.[A-Za-z]+)*\.)$")
_NUMBERED_LIST_RE = re.compile(r"(?:^|\n)[ \t]*\d+\.$")
_ABBREVIATIONS = frozenset(
    {
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "st.",
        "jr.",
        "sr.",
        "vs.",
        "etc.",
        "a.m.",
        "p.m.",
        "e.g.",
        "i.e.",
        "u.s.",
    }
)
_STREAM_CLAUSE_QUEUE_SIZE = 2
_STREAM_CHUNK_BUFFER = 8
_STREAM_SLOT_POLL_S = 0.05


@runtime_checkable
class _AsyncCloseable(Protocol):
    async def aclose(self) -> None: ...


class TTSEngine(Protocol):
    sample_rate: int

    def synthesize(
        self,
        text: str,
        tone: Tone,
        on_chunk: Callable[[NDArray[np.float32]], None] | None = None,
    ) -> NDArray[np.float32]: ...

    def warmup(self, text: str = "Ready.") -> None: ...


class PttsEngine:
    def __init__(
        self,
        voices: Mapping[Tone, str],
        num_threads: int,
        quant: str | None = None,
    ) -> None:
        if num_threads <= 0:
            raise ValueError(f"num_threads must be > 0, got {num_threads}")
        if set(voices) != set(_TONES):
            raise ValueError(f"voices must define exact tones {_TONES}, got {tuple(voices)}")
        cleaned: dict[Tone, str] = {}
        for tone in _TONES:
            voice = voices[tone].strip()
            if not voice:
                raise ValueError(f"voices[{tone!r}] must be non-empty")
            cleaned[tone] = voice

        import ptts

        # Global thread pool is sized once before first TTS load
        ptts.set_num_threads(num_threads)
        self._tts = ptts.TTS(lang="en", voice=cleaned["neutral"], quant=quant)
        self.sample_rate: int = int(self._tts.sample_rate)
        self._voices = cleaned
        # Serialize native TTS calls so an abandoned barge-in worker cannot race the next turn
        self._lock = threading.Lock()

    def synthesize(
        self,
        text: str,
        tone: Tone,
        on_chunk: Callable[[NDArray[np.float32]], None] | None = None,
    ) -> NDArray[np.float32]:
        chunks: list[NDArray[np.float32]] = []
        with self._lock, self._tts.stream(text, voice=self._voices[tone]) as stream:
            for chunk in stream:
                arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    chunks.append(arr)
                    if on_chunk is not None:
                        on_chunk(arr)
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)

    def warmup(self, text: str = "Ready.") -> None:
        for tone in _TONES:
            self.synthesize(text, tone)


class KokoroEngine:
    def __init__(
        self,
        model_dir: Path,
        sids: Mapping[Tone, int],
        num_threads: int,
    ) -> None:
        if num_threads <= 0:
            raise ValueError(f"num_threads must be > 0, got {num_threads}")
        if set(sids) != set(_TONES):
            raise ValueError(f"sids must define exact tones {_TONES}, got {tuple(sids)}")
        cleaned: dict[Tone, int] = {}
        for tone in _TONES:
            sid = sids[tone]
            if isinstance(sid, bool) or sid < 0:
                raise ValueError(f"sids[{tone!r}] must be a non-negative int, got {sid!r}")
            cleaned[tone] = sid

        def _pick(*names: str) -> Path | None:
            return next((p for n in names if (p := model_dir / n).is_file()), None)

        model = _pick("model.int8.onnx", "model.onnx")
        lex = _pick("lexicon-us-en.txt", "lexicon.txt")
        voices = model_dir / "voices.bin"
        tokens = model_dir / "tokens.txt"
        data_dir = model_dir / "espeak-ng-data"
        if model is None or not voices.is_file() or not tokens.is_file() or not data_dir.is_dir():
            raise FileNotFoundError(f"Missing Kokoro files or espeak-ng-data in {model_dir}")

        import sherpa_onnx  # type: ignore[import-untyped]

        k_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(model),
            voices=str(voices),
            tokens=str(tokens),
            data_dir=str(data_dir),
            lexicon=str(lex) if lex is not None else "",
        )
        m_cfg = sherpa_onnx.OfflineTtsModelConfig(
            kokoro=k_cfg, num_threads=num_threads, provider="cpu"
        )
        tts_cfg = sherpa_onnx.OfflineTtsConfig(model=m_cfg, max_num_sentences=1, silence_scale=0.2)
        if not tts_cfg.validate():
            raise ValueError(f"Invalid Kokoro OfflineTtsConfig for {model_dir}")
        self._tts = sherpa_onnx.OfflineTts(tts_cfg)
        num_speakers = int(self._tts.num_speakers)
        if num_speakers > 0:
            for tone, sid in cleaned.items():
                if sid >= num_speakers:
                    raise ValueError(
                        f"sids[{tone!r}]={sid} out of range for Kokoro model "
                        f"with {num_speakers} speakers"
                    )
        self.sample_rate: int = int(self._tts.sample_rate)
        self._sids = cleaned
        # Serialize native sherpa-onnx calls across barge-in teardown and next turn
        self._lock = threading.Lock()

    def synthesize(
        self,
        text: str,
        tone: Tone,
        on_chunk: Callable[[NDArray[np.float32]], None] | None = None,
    ) -> NDArray[np.float32]:
        chunks: list[NDArray[np.float32]] = []

        def _cb(samples: NDArray[np.float32], _progress: float) -> int:
            # Copy out of sherpa-onnx C++ buffer before callback returns
            arr = np.array(samples, dtype=np.float32, copy=True).reshape(-1)
            if arr.size > 0:
                chunks.append(arr)
                if on_chunk is not None:
                    on_chunk(arr)
            return 1

        with self._lock:
            self._tts.generate(text, sid=self._sids[tone], speed=1.0, callback=_cb)
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)

    def warmup(self, text: str = "Ready.") -> None:
        for tone in _TONES:
            self.synthesize(text, tone)


def _parse_kokoro_sids(voices: Mapping[Tone, str]) -> dict[Tone, int]:
    if set(voices) != set(_TONES):
        raise ValueError(f"voices must define exact tones {_TONES}, got {tuple(voices)}")
    parsed: dict[Tone, int] = {}
    for tone in _TONES:
        raw = voices[tone].strip()
        try:
            sid = int(raw)
        except ValueError as exc:
            raise ValueError(
                f"Kokoro voice for {tone!r} must be a non-negative integer SID, got {raw!r}"
            ) from exc
        if sid < 0:
            raise ValueError(f"Kokoro SID for {tone!r} must be >= 0, got {sid}")
        parsed[tone] = sid
    return parsed


def create_tts_engine(
    cfg: TTSConfig,
    *,
    kokoro_dir: Path | None = None,
    kokoro_sids: Mapping[Tone, int] | None = None,
    ptts_quant: str | None = None,
) -> TTSEngine:
    if cfg.engine == "ptts":
        return PttsEngine(cfg.voices, cfg.num_threads, quant=ptts_quant)
    if cfg.engine == "kokoro":
        sids = _parse_kokoro_sids(cfg.voices) if kokoro_sids is None else kokoro_sids
        return KokoroEngine(
            DEFAULT_KOKORO_DIR if kokoro_dir is None else kokoro_dir,
            sids,
            cfg.num_threads,
        )
    raise ValueError(f"Unsupported TTS engine: {cfg.engine!r}")


def sanitize_for_speech(text: str) -> str:
    cleaned = _MD_HEADING_RE.sub("", text)
    cleaned = _MD_BULLET_RE.sub("", cleaned)
    cleaned = _MD_STRIP_RE.sub("", cleaned).replace("•", " ")
    cleaned = _MD_UNDERSCORE_RE.sub("", cleaned)
    return " ".join(cleaned.split())


def _has_spoken_content(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


def _is_non_sentence_dot(text: str, dot_idx: int) -> bool:
    prefix = text[: dot_idx + 1]
    if _NUMBERED_LIST_RE.search(prefix) is not None:
        return True
    match = _ABBREV_TAIL_RE.search(prefix)
    if match is None:
        return False
    start = match.start(1)
    if start > 0 and text[start - 1].isalpha():
        return False
    return match.group(1).lower() in _ABBREVIATIONS


def _find_sentence_end(buf: str) -> int | None:
    for match in _SENTENCE_END_RE.finditer(buf):
        if match.group(1) == "." and _is_non_sentence_dot(buf, match.start()):
            continue
        return match.end()
    return None


def _find_split_index(buf: str, limit: int) -> int:
    # Require trailing whitespace for ,;: so decimals/times/thousands (1,000, 3:15) stay intact
    for idx in range(limit - 1, -1, -1):
        ch = buf[idx]
        if (
            ch in "\u2014\u2013" or (ch in ",;:" and buf[idx + 1].isspace())
        ) and _has_spoken_content(buf[: idx + 1]):
            return idx + 1
    for idx in range(limit, 0, -1):
        if buf[idx].isspace():
            return idx
    return limit


class StreamingClauseChunker:
    def __init__(self, max_clause_chars: int = 150) -> None:
        if isinstance(max_clause_chars, bool) or max_clause_chars <= 0:
            raise ValueError(f"max_clause_chars must be a positive int, got {max_clause_chars!r}")
        self._max_clause_chars = max_clause_chars
        self._buf = ""

    def feed(self, token: str) -> list[str]:
        if not token:
            return []
        self._buf = (self._buf + token).lstrip()
        return self._drain(final=False)

    def flush(self) -> list[str]:
        self._buf = self._buf.lstrip()
        out = self._drain(final=True)
        self._buf = ""
        return out

    def _emit_if_spoken(self, raw: str, out: list[str]) -> None:
        cleaned = sanitize_for_speech(raw)
        if _has_spoken_content(cleaned):
            out.append(cleaned)

    def _drain(self, *, final: bool) -> list[str]:
        out: list[str] = []
        limit = self._max_clause_chars
        while self._buf:
            sent_end = _find_sentence_end(self._buf)
            if sent_end is not None:
                candidate = sanitize_for_speech(self._buf[:sent_end])
                if len(candidate) <= limit:
                    if _has_spoken_content(candidate):
                        out.append(candidate)
                    self._buf = self._buf[sent_end:].lstrip()
                    continue
            if len(self._buf) > limit:
                cut = _find_split_index(self._buf, limit)
                self._emit_if_spoken(self._buf[:cut], out)
                self._buf = self._buf[cut:].lstrip()
                continue
            if final:
                self._emit_if_spoken(self._buf, out)
                self._buf = ""
            break
        return out


async def _cancel_task_uninterruptibly(task: asyncio.Task[None]) -> asyncio.CancelledError | None:
    if not task.done():
        task.cancel()
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            cancelled = exc
    if not task.cancelled():
        task.exception()
    return cancelled


async def stream_tts_chunks(
    tokens: AsyncIterator[str],
    engine: TTSEngine,
    tone: Tone,
    *,
    max_clause_chars: int = 150,
) -> AsyncGenerator[NDArray[np.float32], None]:
    chunker = StreamingClauseChunker(max_clause_chars=max_clause_chars)
    loop = asyncio.get_running_loop()
    clause_queue: asyncio.Queue[str | BaseException | None] = asyncio.Queue(
        maxsize=_STREAM_CLAUSE_QUEUE_SIZE
    )
    chunk_queue: asyncio.Queue[NDArray[np.float32] | BaseException | None] = asyncio.Queue()
    # Semaphore caps in-flight audio chunks without risking QueueFull in call_soon_threadsafe
    slots = threading.Semaphore(_STREAM_CHUNK_BUFFER)
    stop_event = threading.Event()

    def _enqueue_chunk(chunk: NDArray[np.float32]) -> bool:
        arr = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if arr.size == 0 or stop_event.is_set():
            return False
        while not stop_event.is_set():
            if slots.acquire(timeout=_STREAM_SLOT_POLL_S):
                if stop_event.is_set():
                    slots.release()
                    return False
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(chunk_queue.put_nowait, arr)
                return True
        return False

    def _synth_clause(clause: str) -> None:
        emitted = False

        def _on_chunk(chunk: NDArray[np.float32]) -> None:
            nonlocal emitted
            if _enqueue_chunk(chunk):
                emitted = True

        result = engine.synthesize(clause, tone, on_chunk=_on_chunk)
        if not emitted:
            _enqueue_chunk(result)

    def _push_clause_error(exc: BaseException) -> None:
        if stop_event.is_set() or synth_task.done():
            return
        while not clause_queue.empty():
            with suppress(asyncio.QueueEmpty):
                clause_queue.get_nowait()
        with suppress(asyncio.QueueFull):
            clause_queue.put_nowait(exc)

    async def _read_tokens() -> None:
        try:
            async for token in tokens:
                if stop_event.is_set():
                    return
                for clause in chunker.feed(token):
                    await clause_queue.put(clause)
            for clause in chunker.flush():
                await clause_queue.put(clause)
            await clause_queue.put(None)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            _push_clause_error(exc)

    async def _synth_worker() -> None:
        try:
            while not stop_event.is_set():
                item = await clause_queue.get()
                if item is None or isinstance(item, BaseException):
                    chunk_queue.put_nowait(item)
                    return
                if stop_event.is_set():
                    return
                await asyncio.to_thread(_synth_clause, item)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            chunk_queue.put_nowait(exc)

    synth_task = asyncio.create_task(_synth_worker())
    reader_task = asyncio.create_task(_read_tokens())
    try:
        while True:
            item = await chunk_queue.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            slots.release()
            yield item
    finally:
        stop_event.set()
        slots.release()
        outer_cancel: asyncio.CancelledError | None = None
        for task in (reader_task, synth_task):
            if (err := await _cancel_task_uninterruptibly(task)) is not None:
                outer_cancel = err
        if isinstance(tokens, _AsyncCloseable):
            # Close upstream LLM/SSE token stream after reader_task exits so it never leaks
            close_task = asyncio.create_task(tokens.aclose())
            while not close_task.done():
                try:
                    await asyncio.wait((close_task,))
                except asyncio.CancelledError as exc:
                    outer_cancel = exc
            if not close_task.cancelled():
                close_task.result()
        if outer_cancel is not None:
            raise outer_cancel


def filler_wav_path(fillers_dir: Path, category: FillerCategory, tone: Tone, index: int) -> Path:
    if category not in _FILLER_CATEGORIES:
        raise ValueError(f"invalid filler category: {category!r}")
    if tone not in _TONES:
        raise ValueError(f"invalid tone: {tone!r}")
    if isinstance(index, bool) or index < 0:
        raise ValueError(f"filler index must be a non-negative int, got {index!r}")
    return fillers_dir / f"{category}_{tone}_{index}.wav"


def notice_wav_path(fillers_dir: Path, key: str, tone: Tone) -> Path:
    cleaned = key.strip()
    if not _NOTICE_KEY_RE.fullmatch(cleaned):
        raise ValueError(f"invalid notice key: {key!r}")
    if tone not in _TONES:
        raise ValueError(f"invalid tone: {tone!r}")
    return fillers_dir / f"notice_{cleaned}_{tone}.wav"


def iter_prompt_audio_specs(
    prompts: PromptsConfig, fillers_dir: Path
) -> Iterator[tuple[Path, str, Tone]]:
    categories: tuple[tuple[FillerCategory, TonePhrases], ...] = (
        ("greetings", prompts.greetings),
        ("tier3_fillers", prompts.tier3_fillers),
        ("tier4_fillers", prompts.tier4_fillers),
        ("tool_fillers", prompts.tool_fillers),
    )
    for category, phrases in categories:
        for tone in _TONES:
            for index, text in enumerate(phrases.for_tone(tone)):
                yield filler_wav_path(fillers_dir, category, tone, index), text, tone
    notices: tuple[tuple[str, str], ...] = (
        ("gemini_offline", prompts.notices.gemini_offline),
        ("memory_overflow", prompts.notices.memory_overflow),
        ("gemini_replay_missing", prompts.notices.gemini_replay_missing),
        ("gemini_replay_blocked", prompts.notices.gemini_replay_blocked),
    )
    for key, text in notices:
        for tone in _TONES:
            yield notice_wav_path(fillers_dir, key, tone), text, tone
