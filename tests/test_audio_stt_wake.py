from __future__ import annotations

import tempfile
import unittest
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from audio.stt import StreamTracker, TranscriptLine, is_follow_up_speech, strip_wake_residue
from audio.wake_word import WakeDetection, WakeWordDetector
from core.config import WakeWordEntry, WakeWordsConfig


@dataclass
class _FakeLine:
    text: str
    start_time: float
    duration: float
    audio_data: Sequence[float] | None = None


@dataclass
class LineStarted:
    line: TranscriptLine | None = None


@dataclass
class LineCompleted:
    line: TranscriptLine | None = None


@dataclass
class Error:
    error: object


class _FakeWakeModel:
    def __init__(self, scores: Mapping[str, float]) -> None:
        self.scores = scores
        self.reset_calls = 0

    def predict(self, audio: NDArray[np.int16]) -> Mapping[str, float]:
        assert audio.dtype == np.int16
        return self.scores

    def reset(self) -> None:
        self.reset_calls += 1


class TestSttHelpers(unittest.TestCase):
    def test_strip_wake_residue(self) -> None:
        for raw, expected in (
            ("Hey Jarvis, what time is it?", "what time is it?"),
            ("Hey. Jarvis, what time?", "what time?"),
            ("Hey! Babe, stop", "stop"),
            ("Hey Jarvis - what time?", "what time?"),
            ("Hey Jarvis, -12 degrees", "-12 degrees"),
            ("jarvis. set a timer", "set a timer"),
            ("  Hey, Babe! Stop  ", "Stop"),
            ("babe", ""),
            ("What's the weather?", "What's the weather?"),
            ("Jarvison called earlier", "Jarvison called earlier"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(strip_wake_residue(raw), expected)

    def test_is_follow_up_speech_exemptions_and_thresholds(self) -> None:
        def check(rms: float, dur: float, text: str) -> bool:
            return is_follow_up_speech(rms, dur, text, rms_threshold=0.015, min_duration_s=0.35)

        for short_reply in ("yes", "no", "stop", "yeah", "thanks", "Thank you!", "cancel", "bye"):
            with self.subTest(short_reply=short_reply):
                self.assertTrue(check(0.030, 0.20, short_reply))

        self.assertFalse(check(0.010, 0.20, "yes"))
        self.assertFalse(check(0.050, 0.0, "yes"))
        self.assertFalse(check(0.050, 0.20, "what time is it"))
        self.assertFalse(check(0.010, 1.0, "what time is it"))
        self.assertFalse(check(0.050, 0.50, "   ... "))
        for filler in ("uh", "um", "hmm", "mm", "oh uh", "ah huh"):
            with self.subTest(filler=filler):
                self.assertFalse(check(0.050, 0.50, filler))
        self.assertTrue(check(0.030, 0.80, "um set a timer for five minutes"))

    def test_stream_tracker_records_and_rms(self) -> None:
        tracker = StreamTracker(sample_rate=100)
        tracker.on_audio_chunk(np.zeros(50, dtype=np.float32))
        tracker.on_audio_chunk(np.full(50, 0.4, dtype=np.float32))
        tracker.on_audio_chunk(np.zeros(50, dtype=np.float32))
        tracker.handle_event(LineStarted())
        self.assertTrue(tracker.saw_line_started)
        self.assertIsNotNone(tracker.started_at)
        tracker.handle_event(LineCompleted(_FakeLine("hello", 0.5, 0.5)))
        tracker.handle_event(LineCompleted(_FakeLine("world", 0.0, 0.2, [0.2] * 20)))
        self.assertAlmostEqual(tracker.records[0].rms, 0.4, places=5)
        self.assertAlmostEqual(tracker.records[1].rms, 0.2, places=5)
        self.assertAlmostEqual(tracker.peak_rms, 0.4, places=5)
        self.assertEqual(tracker.full_text(), "hello world")
        tracker.raise_if_error()

    def test_stream_tracker_preserves_first_error_and_wraps_non_exception(self) -> None:
        tracker = StreamTracker(sample_rate=100)
        tracker.handle_event(Error("native crash code -5"))
        tracker.handle_event(Error(ValueError("second error")))
        with self.assertRaisesRegex(RuntimeError, "native crash code -5"):
            tracker.raise_if_error()


class TestWakeWordDetector(unittest.TestCase):
    def _make_cfg(self) -> tuple[WakeWordsConfig, WakeWordEntry, WakeWordEntry]:
        jarvis = WakeWordEntry(
            name="hey_jarvis_v0.1",
            tone="neutral",
            threshold=0.7,
            model_path="models/wake_words/hey_jarvis_v0.1.onnx",
        )
        babe = WakeWordEntry(
            name="hey_babe",
            tone="sassy",
            threshold=0.1,
            model_path="models/wake_words/hey_babe.onnx",
        )
        return WakeWordsConfig(models_dir="models/wake_words", entries=(jarvis, babe)), jarvis, babe

    def test_per_model_threshold_before_max_and_reset(self) -> None:
        cfg, jarvis, babe = self._make_cfg()
        chunk = np.zeros(1280, dtype=np.int16)

        # Sub-threshold jarvis (0.65 < 0.7) must not mask triggered babe (0.25 >= 0.1)
        fake = _FakeWakeModel({"hey_jarvis_v0.1": 0.65, "hey_babe": 0.25})
        detector = WakeWordDetector(cfg, model=fake)
        self.assertEqual(detector.detect(chunk), WakeDetection(entry=babe, score=0.25))

        fake.scores = {"hey_jarvis_v0.1": 0.80, "hey_babe": 0.50}
        self.assertEqual(detector.detect(chunk), WakeDetection(entry=jarvis, score=0.80))

        fake.scores = {"hey_jarvis_v0.1": 0.69, "hey_babe": 0.09}
        self.assertIsNone(detector.detect(chunk))

        fake.scores = {"hey_jarvis_v0.1": 0.0, "hey_babe": 0.1}
        self.assertEqual(detector.detect(chunk), WakeDetection(entry=babe, score=0.1))

        detector.reset()
        self.assertEqual(fake.reset_calls, 1)

    def test_invalid_audio_array_raises_value_error(self) -> None:
        cfg, _, _ = self._make_cfg()
        detector = WakeWordDetector(cfg, model=_FakeWakeModel({}))
        with self.assertRaises(ValueError):
            detector.detect(np.zeros((2, 1280), dtype=np.int16))
        with self.assertRaises(ValueError):
            detector.detect(cast(NDArray[np.int16], np.zeros(1280, dtype=np.float32)))

    def test_missing_score_key_raises_key_error(self) -> None:
        cfg, _, _ = self._make_cfg()
        detector = WakeWordDetector(cfg, model=_FakeWakeModel({"hey_jarvis_v0.1": 0.0}))
        with self.assertRaises(KeyError):
            detector.detect(np.zeros(1280, dtype=np.int16))

    def test_missing_model_file_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing_wake.onnx"
            cfg = WakeWordsConfig(
                models_dir=tmp,
                entries=(WakeWordEntry("missing", "neutral", 0.5, str(missing)),),
            )
            with self.assertRaises(FileNotFoundError):
                WakeWordDetector(cfg)


if __name__ == "__main__":
    unittest.main()
