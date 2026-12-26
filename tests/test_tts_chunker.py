from __future__ import annotations

import asyncio
import threading
import wave
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from audio.tts import (
    FillerCategory,
    StreamingClauseChunker,
    filler_wav_path,
    iter_prompt_audio_specs,
    notice_wav_path,
    sanitize_for_speech,
    stream_tts_chunks,
)
from core.config import Tone, load_config, load_prompts
from scripts import generate_fillers as gen_mod


class _FatalSignal(BaseException):
    pass


class _FakeTTSEngine:
    def __init__(
        self,
        sample_rate: int = 24000,
        *,
        chunks_per_call: int = 2,
        fail_on_clause: str | None = None,
        fail_exc: BaseException | None = None,
        use_callback: bool = True,
        pause_after_first_chunk: threading.Event | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.calls: list[tuple[str, Tone]] = []
        self._chunks_per_call = chunks_per_call
        self._fail_on_clause = fail_on_clause
        self._fail_exc = fail_exc
        self._use_callback = use_callback
        self._pause = pause_after_first_chunk
        self._first_emitted = False

    def synthesize(
        self,
        text: str,
        tone: Tone,
        on_chunk: Callable[[NDArray[np.float32]], None] | None = None,
    ) -> NDArray[np.float32]:
        self.calls.append((text, tone))
        if self._fail_on_clause is not None and self._fail_on_clause in text:
            raise self._fail_exc or RuntimeError(f"tts boom: {text}")
        part_len = (self.sample_rate // 4) // self._chunks_per_call
        parts: list[NDArray[np.float32]] = []
        for idx in range(self._chunks_per_call):
            arr = np.full(part_len, np.float32(0.1 * (idx + 1)), dtype=np.float32)
            parts.append(arr)
            if self._use_callback and on_chunk is not None:
                on_chunk(arr)
                if idx == 0 and self._pause is not None and not self._first_emitted:
                    self._first_emitted = True
                    self._pause.wait(timeout=5.0)
        return np.concatenate(parts)

    def warmup(self, text: str = "Ready.") -> None:
        self.synthesize(text, "neutral")


def test_sanitize_for_speech_strips_markdown_and_preserves_spoken_tokens() -> None:
    raw = (
        "## Québec Forecast\n"
        "- It's **-12°C** (`feels` like _-2.5_) in Montréal & Saint-Jérôme.\n"
        "• Check-in is at 3:15 PM for twenty-one guests; snow is 1.2 cm.\n"
        "  -   __Don't__ forget l'hiver or foo_bar!\n"
    )
    assert sanitize_for_speech(raw) == (
        "Québec Forecast It's -12°C (feels like -2.5) in Montréal & Saint-Jérôme. "
        "Check-in is at 3:15 PM for twenty-one guests; snow is 1.2 cm. "
        "Don't forget l'hiver or foo_bar!"
    )
    assert sanitize_for_speech("- -12°C") == "-12°C"
    assert sanitize_for_speech("###   ") == ""


def test_chunker_validation_decimals_abbreviations_and_numbered_lists() -> None:
    for bad in (0, -10, True, False):
        with pytest.raises(ValueError):
            StreamingClauseChunker(max_clause_chars=bad)

    chunker = StreamingClauseChunker(max_clause_chars=150)
    tokens = [
        "Ask ", "Dr.", " Smith, ", "Mr. ", "Mrs. ", "Ms. ", "Jr. ", "vs. ", "Sr. ",
        "on St. ", "Laurent, ", "e.g. ", "U.S. ", "trips, ", "i.e. ", "etc. ",
        "at 3:15 p.m. ", "or 8 a.m. ", "at 1.", "2°C and 3.14.", " Next ", "sentence!",
    ]
    emitted = [clause for tok in tokens for clause in chunker.feed(tok)]
    assert emitted == [
        "Ask Dr. Smith, Mr. Mrs. Ms. Jr. vs. Sr. on St. Laurent, e.g. U.S. trips, "
        "i.e. etc. at 3:15 p.m. or 8 a.m. at 1.2°C and 3.14."
    ]
    assert chunker.flush() == ["Next sentence!"]
    assert chunker.flush() == []

    # Numbered lists keep ordinals attached, while mid-sentence numbers still split
    lists = StreamingClauseChunker(max_clause_chars=150)
    list_out = lists.feed("Here are two tips:\n1. Wear a coat.\n2. Drive safe.") + lists.flush()
    assert list_out == ["Here are two tips: 1. Wear a coat.", "2. Drive safe."]
    mid = StreamingClauseChunker(max_clause_chars=150)
    assert mid.feed("The answer is 1. Next.") + mid.flush() == ["The answer is 1.", "Next."]
    bare = StreamingClauseChunker(max_clause_chars=150)
    assert bare.feed("1.") + bare.flush() == ["1."]


def test_chunker_enforces_max_clause_chars_and_drops_punctuation() -> None:
    chunker = StreamingClauseChunker(max_clause_chars=24)
    out = chunker.feed("Meet at 3:15 PM, bring 1,000 maps; then go—fast before the rain starts")
    out.extend(chunker.flush())
    assert out == [
        "Meet at 3:15 PM,",
        "bring 1,000 maps;",
        "then go—",
        "fast before the rain",
        "starts",
    ]
    assert all(len(c) <= 24 for c in out)

    hard = StreamingClauseChunker(max_clause_chars=10)
    pieces = hard.feed("abcdefghijklmno hello world") + hard.flush()
    assert pieces == ["abcdefghij", "klmno", "hello", "world"]
    assert all(len(c) <= 10 for c in pieces)

    punct = StreamingClauseChunker(max_clause_chars=20)
    assert punct.feed("... *** — ") == []
    assert punct.flush() == []


async def test_stream_tts_chunks_incremental_before_clause_or_tokens_finish() -> None:
    resume_synth = threading.Event()
    resume_tokens = asyncio.Event()
    engine = _FakeTTSEngine(chunks_per_call=2, pause_after_first_chunk=resume_synth)

    async def _tokens() -> AsyncIterator[str]:
        yield "First clause. "
        await resume_tokens.wait()
        yield "Second clause."

    gen = stream_tts_chunks(_tokens(), engine, "sassy", max_clause_chars=150)
    try:
        first_chunk = await asyncio.wait_for(anext(gen), timeout=2.0)
        assert first_chunk.dtype == np.float32 and np.allclose(first_chunk, 0.1)
        assert engine.calls == [("First clause.", "sassy")]

        resume_synth.set()
        assert np.allclose(await asyncio.wait_for(anext(gen), timeout=2.0), 0.2)

        resume_tokens.set()
        rest = [chunk async for chunk in gen]
        assert len(rest) == 2
        assert engine.calls == [("First clause.", "sassy"), ("Second clause.", "sassy")]
    finally:
        resume_synth.set()
        resume_tokens.set()
        await gen.aclose()


async def test_stream_tts_chunks_closes_tokens_and_propagates_errors() -> None:
    gate = threading.Event()
    engine = _FakeTTSEngine(chunks_per_call=2, pause_after_first_chunk=gate)
    closed_barge = False

    async def _many_clauses() -> AsyncIterator[str]:
        nonlocal closed_barge
        try:
            for idx in range(1, 6):
                yield f"Clause {idx}. "
        finally:
            closed_barge = True

    gen = stream_tts_chunks(_many_clauses(), engine, "neutral")
    try:
        assert (await asyncio.wait_for(anext(gen), timeout=2.0)).size > 0
        await gen.aclose()
    finally:
        gate.set()
    assert closed_barge
    assert engine.calls == [("Clause 1.", "neutral")]

    # TTS engine error closes upstream token stream cleanly
    closed_on_err = False

    async def _slow_tokens() -> AsyncIterator[str]:
        nonlocal closed_on_err
        try:
            yield "Trigger fail. "
            await asyncio.Future()
        finally:
            closed_on_err = True

    with pytest.raises(RuntimeError, match="tts boom"):
        _ = [
            c
            async for c in stream_tts_chunks(
                _slow_tokens(), _FakeTTSEngine(fail_on_clause="Trigger fail"), "neutral"
            )
        ]
    assert closed_on_err

    # Non-Exception BaseException from token stream and TTS engine propagate without hanging
    async def _fatal_tokens() -> AsyncIterator[str]:
        yield "Hello. "
        raise _FatalSignal("token fatal")

    with pytest.raises(_FatalSignal, match="token fatal"):
        await asyncio.wait_for(
            _collect(stream_tts_chunks(_fatal_tokens(), _FakeTTSEngine(), "neutral")), timeout=2.0
        )

    async def _single() -> AsyncIterator[str]:
        yield "Trigger fatal."

    fatal_engine = _FakeTTSEngine(fail_on_clause="Trigger", fail_exc=_FatalSignal("tts fatal"))
    with pytest.raises(_FatalSignal, match="tts fatal"):
        await asyncio.wait_for(
            _collect(stream_tts_chunks(_single(), fatal_engine, "neutral")), timeout=2.0
        )

    chunks = await _collect(
        stream_tts_chunks(_single(), _FakeTTSEngine(use_callback=False), "neutral")
    )
    assert len(chunks) == 1 and chunks[0].size == 6000


async def _collect(gen: AsyncIterator[NDArray[np.float32]]) -> list[NDArray[np.float32]]:
    return [chunk async for chunk in gen]


def test_generate_fillers_parity_resampling_idempotency_and_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = load_config()
    prompts = load_prompts()
    engine = _FakeTTSEngine(sample_rate=24000)

    generated = gen_mod.generate_fillers(cfg, prompts, engine=engine, fillers_dir=tmp_path)
    expected_specs = list(iter_prompt_audio_specs(prompts, tmp_path))
    assert len(generated) == len(expected_specs) and len(expected_specs) > 0
    assert set(generated) == {path for path, _, _ in expected_specs}

    categories: tuple[FillerCategory, ...] = (
        "greetings", "tier3_fillers", "tier4_fillers", "tool_fillers",
    )
    for cat in categories:
        for tone in ("neutral", "sassy"):
            assert filler_wav_path(tmp_path, cat, tone, 0).is_file()
    notice_keys = (
        "gemini_offline", "memory_overflow", "gemini_replay_missing", "gemini_replay_blocked",
    )
    for key in notice_keys:
        assert notice_wav_path(tmp_path, key, "neutral").is_file()
        assert notice_wav_path(tmp_path, key, "sassy").is_file()

    for wav_path in generated:
        with wave.open(str(wav_path), "rb") as wav:
            info = (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes())
            assert info == (1, 2, 16000, 4000)

    calls_before = len(engine.calls)
    assert gen_mod.generate_fillers(cfg, prompts, engine=engine, fillers_dir=tmp_path) == []
    assert len(engine.calls) == calls_before

    forced = gen_mod.generate_fillers(cfg, prompts, engine=engine, fillers_dir=tmp_path, force=True)
    assert len(forced) == len(expected_specs)
    assert len(engine.calls) == calls_before + len(expected_specs)

    for bad_idx in (-1, True):
        with pytest.raises(ValueError):
            filler_wav_path(tmp_path, "greetings", "neutral", bad_idx)
    with pytest.raises(ValueError):
        filler_wav_path(tmp_path, "invalid", "neutral", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        filler_wav_path(tmp_path, "greetings", "angry", 0)  # type: ignore[arg-type]
    for bad_key in ("", "../bad", "Bad-Key"):
        with pytest.raises(ValueError):
            notice_wav_path(tmp_path, bad_key, "neutral")
    with pytest.raises(ValueError):
        notice_wav_path(tmp_path, "gemini_offline", "angry")  # type: ignore[arg-type]

    assert gen_mod.main(["--dry-run"]) == 0
    assert "Dry run" in capsys.readouterr().out
