from __future__ import annotations

import argparse
import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

VOICE_SHAPE: tuple[int, int, int] = (510, 1, 256)
VOICE_BYTES: int = 510 * 256 * 4


def _check_voices(voices: NDArray[np.float32]) -> None:
    if voices.ndim != 4 or voices.shape[1:] != VOICE_SHAPE or voices.shape[0] <= 0:
        raise ValueError(f"voices must have shape (N>0, 510, 1, 256), got {voices.shape}")


def load_voices_bin(path: Path) -> NDArray[np.float32]:
    raw = path.read_bytes()
    if len(raw) == 0 or len(raw) % VOICE_BYTES != 0:
        raise ValueError(f"{path} size {len(raw)} is not a positive multiple of {VOICE_BYTES}")
    arr = np.frombuffer(raw, dtype="<f4").reshape((len(raw) // VOICE_BYTES, *VOICE_SHAPE))
    return np.ascontiguousarray(arr, dtype=np.float32)


def blend_speakers(
    voices: NDArray[np.float32], weights: Sequence[tuple[int, float]]
) -> NDArray[np.float32]:
    _check_voices(voices)
    if not weights:
        raise ValueError("weights must be non-empty")
    total = 0.0
    for sid, weight in weights:
        if not 0 <= sid < voices.shape[0]:
            raise ValueError(f"speaker id {sid} out of range [0, {voices.shape[0] - 1}]")
        if not math.isfinite(weight) or weight <= 0.0:
            raise ValueError(f"weight for sid {sid} must be finite and > 0, got {weight!r}")
        total += weight
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"total blend weight must be finite and > 0, got {total!r}")
    out = sum(
        (voices[sid].astype(np.float64) * (w / total) for sid, w in weights),
        np.zeros(VOICE_SHAPE, dtype=np.float64),
    )
    return out.astype(np.float32)


def save_voices_bin(path: Path, voices: NDArray[np.float32]) -> None:
    _check_voices(voices)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.ascontiguousarray(voices, dtype="<f4").tobytes())


def _parse_blend(spec: str) -> list[tuple[int, float]]:
    pairs: list[tuple[int, float]] = []
    for item in spec.split(","):
        if ":" not in item:
            raise ValueError(f"invalid blend term {item!r}; expected SID:WEIGHT")
        sid_s, weight_s = item.split(":", maxsplit=1)
        pairs.append((int(sid_s.strip()), float(weight_s.strip())))
    return pairs


def _load_npy(path: Path) -> NDArray[np.float32]:
    arr = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    arr = arr.reshape(VOICE_SHAPE) if arr.shape == (510, 256) else arr
    if arr.shape != VOICE_SHAPE or not np.all(np.isfinite(arr)):
        raise ValueError(f"{path} must be finite float32 with shape (510, 1, 256) or (510, 256)")
    return np.ascontiguousarray(arr, dtype=np.float32)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect and pack sherpa-onnx Kokoro voices.bin")
    parser.add_argument("--voices", type=Path, required=True)
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--blend", type=str)
    parser.add_argument("--append-npy", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if not (args.info or args.blend or args.append_npy):
        parser.error("specify at least one of --info, --blend, or --append-npy")
    if (args.blend or args.append_npy) and args.out is None:
        parser.error("--out is required with --blend or --append-npy")
    voices = load_voices_bin(args.voices)
    if args.info:
        print(f"speakers={voices.shape[0]} bytes={voices.nbytes}")
    if args.blend:
        voices = np.concatenate([voices, blend_speakers(voices, _parse_blend(args.blend))[None]], 0)
        print(f"sid = {voices.shape[0] - 1}")
    if args.append_npy:
        voices = np.concatenate([voices, _load_npy(args.append_npy)[None]], 0)
        print(f"sid = {voices.shape[0] - 1}")
    if args.out is not None:
        save_voices_bin(args.out, voices)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
