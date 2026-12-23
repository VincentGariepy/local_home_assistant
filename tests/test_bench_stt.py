from __future__ import annotations

import unittest
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from benchmarks import bench_stt as stt


class TestSttHelpers(unittest.TestCase):
    def test_residue_follow_up_and_tracker(self) -> None:
        for raw, expected in (
            ("Hey Jarvis, what time is it?", "what time is it?"),
            ("Hey Jarvis, -12 degrees", "-12 degrees"),
            ("jarvis. set a timer", "set a timer"),
            ("  Hey, Babe! Stop  ", "Stop"),
            ("babe", ""),
            ("What's the weather?", "What's the weather?"),
            ("Jarvison called earlier", "Jarvison called earlier"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(stt.strip_wake_residue(raw), expected)

        def check(rms: float, dur: float, text: str) -> bool:
            return stt.is_follow_up_speech(rms, dur, text, rms_threshold=0.015, min_duration_s=0.35)

        self.assertFalse(check(0.010, 1.0, "what time is it"))
        self.assertFalse(check(0.050, 0.20, "what time is it"))
        self.assertFalse(check(0.050, 0.50, "   ... "))
        for filler in ("uh", "um", "hmm", "mm", "oh uh", "ah huh"):
            with self.subTest(filler=filler):
                self.assertFalse(check(0.050, 0.50, filler))
        for reply in ("Yeah", "stop", "thanks", "Thank you!", "yes", "no", "cancel", "bye", "done"):
            with self.subTest(reply=reply):
                self.assertTrue(check(0.050, 0.50, reply))
        self.assertTrue(check(0.030, 0.80, "um set a timer for five minutes"))

        @dataclass
        class _FakeLine:
            text: str
            start_time: float
            duration: float
            audio_data: Sequence[float] | None = None

        @dataclass
        class LineStarted:
            line: stt._TranscriptLine | None = None

        @dataclass
        class LineCompleted:
            line: stt._TranscriptLine | None = None

        @dataclass
        class Error:
            error: Exception
            line: stt._TranscriptLine | None = None

        tracker = stt._StreamTracker(sample_rate=100)
        tracker.note_chunk(np.zeros(50, dtype=np.float32))
        tracker.note_chunk(np.full(50, 0.4, dtype=np.float32))
        tracker.note_chunk(np.zeros(50, dtype=np.float32))
        tracker.handle_event(LineStarted())
        self.assertTrue(tracker.saw_line_started)
        tracker.handle_event(LineCompleted(_FakeLine("hello", 0.5, 0.5)))
        tracker.handle_event(LineCompleted(_FakeLine("world", 0.0, 0.2, [0.2] * 20)))
        self.assertAlmostEqual(tracker.completed[0].rms, 0.4, places=5)
        self.assertAlmostEqual(tracker.completed[1].rms, 0.2, places=5)
        self.assertEqual(tracker.full_text(), "hello world")
        boom = RuntimeError("stt boom")
        tracker.handle_event(Error(boom))
        self.assertIs(tracker.error, boom)


if __name__ == "__main__":
    unittest.main()
