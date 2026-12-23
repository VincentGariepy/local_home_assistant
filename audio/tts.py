from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol

import numpy as np
import onnxruntime  # type: ignore[import-untyped]  # noqa: F401  # must load before sherpa_onnx
from numpy.typing import NDArray

from core.config import Tone, TTSConfig

_TONES: tuple[Tone, ...] = ("neutral", "sassy")
DEFAULT_KOKORO_DIR = Path("models/tts/kokoro-int8-en-v0_19")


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

    def synthesize(
        self,
        text: str,
        tone: Tone,
        on_chunk: Callable[[NDArray[np.float32]], None] | None = None,
    ) -> NDArray[np.float32]:
        chunks: list[NDArray[np.float32]] = []
        with self._tts.stream(text, voice=self._voices[tone]) as stream:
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
