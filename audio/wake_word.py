from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import onnxruntime  # type: ignore[import-untyped]  # noqa: F401  # must load before openwakeword
from numpy.typing import NDArray

from core.config import WakeWordEntry, WakeWordsConfig


@dataclass(frozen=True, slots=True)
class WakeDetection:
    entry: WakeWordEntry
    score: float


class WakeWordModel(Protocol):
    def predict(self, audio: NDArray[np.int16], /) -> Mapping[str, float]: ...
    def reset(self) -> None: ...


def _load_oww_model(cfg: WakeWordsConfig, expected_stems: Collection[str]) -> WakeWordModel:
    import openwakeword.model  # type: ignore[import-untyped]

    paths = [e.model_path for e in cfg.entries]
    for path in paths:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Missing wake-word model: {path}")
    models_dir = Path(cfg.models_dir)
    extra = {
        key: str(p)
        for key, filename in (
            ("melspec_model_path", "melspectrogram.onnx"),
            ("embedding_model_path", "embedding_model.onnx"),
        )
        if (p := models_dir / filename).is_file()
    }
    loaded = openwakeword.model.Model(
        wakeword_models=paths, inference_framework="onnx", **extra
    )
    missing = set(expected_stems) - set(loaded.models)
    if missing:
        raise RuntimeError(f"Wake-word model keys missing from openwakeword: {sorted(missing)}")
    model_outputs = getattr(loaded, "model_outputs", {})
    for stem in expected_stems:
        n_out = model_outputs.get(stem, 1)
        if n_out != 1:
            raise ValueError(
                f"Wake-word model {stem!r} has {n_out} outputs; expected single-output model"
            )
    return cast(WakeWordModel, loaded)


class WakeWordDetector:
    def __init__(
        self,
        cfg: WakeWordsConfig,
        *,
        model: WakeWordModel | None = None,
    ) -> None:
        self._entries: dict[str, WakeWordEntry] = {
            Path(e.model_path).stem: e for e in cfg.entries
        }
        self._model = _load_oww_model(cfg, self._entries) if model is None else model

    def detect(self, pcm_s16: NDArray[np.int16]) -> WakeDetection | None:
        if pcm_s16.ndim != 1 or pcm_s16.dtype != np.int16:
            raise ValueError(
                f"pcm_s16 must be 1-D int16 audio, got shape={pcm_s16.shape}, dtype={pcm_s16.dtype}"
            )
        scores = self._model.predict(pcm_s16)
        # Filter per-model thresholds before max() so a high sub-threshold score cannot mask a hit
        hits = [
            WakeDetection(entry=entry, score=score)
            for stem, entry in self._entries.items()
            if (score := float(scores[stem])) >= entry.threshold
        ]
        return max(hits, key=lambda d: d.score) if hits else None

    def reset(self) -> None:
        self._model.reset()
