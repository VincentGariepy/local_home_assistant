from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import soxr  # type: ignore[import-untyped]
from numpy.typing import NDArray

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audio.pcm import write_wav_mono_s16
from audio.tts import TTSEngine, create_tts_engine, iter_prompt_audio_specs, sanitize_for_speech
from core.config import AppConfig, PromptsConfig, load_config, load_prompts

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_fillers_dir(cfg: AppConfig, fillers_dir: Path | None) -> Path:
    if fillers_dir is not None:
        return fillers_dir
    raw = Path(cfg.audio.fillers_dir)
    return raw if raw.is_absolute() else _REPO_ROOT / raw


def _resample_if_needed(
    samples: NDArray[np.float32], src_rate: int, dst_rate: int
) -> NDArray[np.float32]:
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError(f"sample rates must be > 0, got src={src_rate}, dst={dst_rate}")
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0 or src_rate == dst_rate:
        return arr
    return np.asarray(soxr.resample(arr, src_rate, dst_rate), dtype=np.float32)


def _write_wav_atomic(path: Path, samples_f32: NDArray[np.float32], sample_rate: int) -> None:
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    try:
        write_wav_mono_s16(tmp_path, samples_f32, sample_rate)
        tmp_path.replace(path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def generate_fillers(
    cfg: AppConfig,
    prompts: PromptsConfig,
    *,
    engine: TTSEngine | None = None,
    fillers_dir: Path | None = None,
    force: bool = False,
) -> list[Path]:
    target_dir = _resolve_fillers_dir(cfg, fillers_dir)
    dst_rate = cfg.audio.sample_rate
    specs = list(iter_prompt_audio_specs(prompts, target_dir))
    pending = [(path, text, tone) for path, text, tone in specs if force or not path.is_file()]
    skipped = len(specs) - len(pending)

    generated: list[Path] = []
    total_samples = 0
    if pending:
        active_engine = create_tts_engine(cfg.tts) if engine is None else engine
        for path, text, tone in pending:
            cleaned = sanitize_for_speech(text)
            if not cleaned:
                raise ValueError(f"Prompt text sanitized to empty for {path.name} ({text!r})")
            raw = active_engine.synthesize(cleaned, tone)
            resampled = _resample_if_needed(raw, active_engine.sample_rate, dst_rate)
            if resampled.size == 0:
                raise RuntimeError(f"TTS produced empty audio for {path.name} ({text!r})")
            _write_wav_atomic(path, resampled, dst_rate)
            generated.append(path)
            total_samples += int(resampled.size)

    duration_s = total_samples / dst_rate
    print(
        f"Fillers summary ({target_dir}): "
        f"generated={len(generated)}, skipped={skipped}, total_audio={duration_s:.2f}s"
    )
    return generated


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-generate cached filler and notice WAV clips")
    parser.add_argument("--force", action="store_true", help="Regenerate existing WAV files")
    parser.add_argument(
        "--dry-run", action="store_true", help="List clips without running TTS or writing files"
    )
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "config/settings.yaml")
    parser.add_argument("--prompts", type=Path, default=_REPO_ROOT / "config/prompts.yaml")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    prompts = load_prompts(args.prompts)
    if args.dry_run:
        target_dir = _resolve_fillers_dir(cfg, None)
        would_gen = 0
        would_skip = 0
        for path, text, tone in iter_prompt_audio_specs(prompts, target_dir):
            exists = path.is_file()
            action = "generate" if args.force or not exists else "skip"
            would_gen += int(action == "generate")
            would_skip += int(action == "skip")
            print(f"[{action}] {path.name} ({tone}): {text}")
        print(f"Dry run ({target_dir}): would_generate={would_gen}, would_skip={would_skip}")
        return 0

    generate_fillers(cfg, prompts, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
