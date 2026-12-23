from __future__ import annotations

import math
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from benchmarks import _audio as audio_io
from scripts import pack_kokoro_voices as pack


class _FakePyAudio:
    def __init__(self, devices: list[dict[str, object]]) -> None:
        self._devices = devices

    def get_device_count(self) -> int:
        return len(self._devices)

    def get_device_info_by_index(self, device_index: int) -> dict[str, object]:
        return self._devices[device_index]


class TestPackKokoroVoices(unittest.TestCase):
    def test_roundtrip_blend_and_errors(self) -> None:
        voices = np.stack([
            np.full(pack.VOICE_SHAPE, 2.0, np.float32),
            np.full(pack.VOICE_SHAPE, 6.0, np.float32),
        ], axis=0)
        blended = pack.blend_speakers(voices, [(0, 3.0), (1, 1.0)])
        self.assertEqual(blended.shape, pack.VOICE_SHAPE)
        self.assertTrue(np.allclose(blended, 3.0))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, out, npy = root / "v.bin", root / "out.bin", root / "e.npy"
            pack.save_voices_bin(src, voices)
            self.assertEqual(src.stat().st_size, 2 * pack.VOICE_BYTES)
            self.assertTrue(np.array_equal(pack.load_voices_bin(src), voices))
            np.save(npy, np.full((510, 256), 9.0, dtype=np.float32))
            rc = pack.main([
                "--voices", str(src), "--blend", "0:0.6,1:0.4",
                "--append-npy", str(npy), "--out", str(out),
            ])
            self.assertEqual(rc, 0)
            packed = pack.load_voices_bin(out)
            self.assertEqual(packed.shape, (4, *pack.VOICE_SHAPE))
            self.assertTrue(np.allclose(packed[2], 3.6) and np.allclose(packed[3], 9.0))
            for name, data in (("empty.bin", b""), ("bad.bin", b"\x00" * (pack.VOICE_BYTES - 4))):
                bad_path = root / name
                bad_path.write_bytes(data)
                with self.subTest(file=name), self.assertRaises(ValueError):
                    pack.load_voices_bin(bad_path)
        for bad in (
            [], [(-1, 1.0)], [(2, 1.0)], [(0, 0.0)], [(0, -0.5)], [(0, math.nan)], [(0, math.inf)],
        ):
            with self.subTest(weights=bad), self.assertRaises(ValueError):
                pack.blend_speakers(voices, bad)


class TestAudioHelpers(unittest.TestCase):
    def test_pcm_resample_device_and_wav(self) -> None:
        samples = np.array([-1.5, -1.0, math.nan, 0.5, math.inf, -math.inf], dtype=np.float32)
        stereo = np.frombuffer(audio_io.to_stereo_int16(samples), dtype="<i2").reshape(-1, 2)
        expected = np.array([-32767, -32767, 0, 16384, 32767, -32767], dtype="<i2")
        self.assertTrue(np.array_equal(stereo[:, 0], expected))
        self.assertTrue(np.array_equal(stereo[:, 1], expected))
        self.assertEqual(audio_io.to_stereo_int16(np.empty(0, dtype=np.float32)), b"")

        chunks = [np.full(2400, 0.25, dtype=np.float32) for _ in range(10)]
        bufs = list(audio_io.resample_stream_to_stereo_s16(chunks, 24000, 16000, 200))
        self.assertEqual(bufs[-1], bytes(3200 * 4))
        self.assertEqual(sum(len(b) for b in bufs[:-1]) // 4, 16000)
        direct = list(
            audio_io.resample_stream_to_stereo_s16([np.full(160, 0.5, np.float32)], 16000, 16000, 0)
        )
        self.assertEqual((len(direct), len(direct[0])), (1, 160 * 4))

        pa = _FakePyAudio([
            {"name": "Built-in HDMI", "maxInputChannels": 0, "maxOutputChannels": 2},
            {"name": "ReSpeaker Lite: USB Audio", "maxInputChannels": 2, "maxOutputChannels": 2},
        ])
        idx = audio_io.find_device_index(
            pa, "respeaker lite", require_input=True, require_output=True
        )
        self.assertEqual(idx, 1)
        with self.assertRaisesRegex(RuntimeError, "Built-in HDMI"):
            audio_io.find_device_index(pa, "Built-in HDMI", require_input=True)
        with self.assertRaisesRegex(RuntimeError, "ReSpeaker Lite"):
            audio_io.find_device_index(pa, "Missing Mic")
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "out.wav"
            audio_io.write_wav_mono_s16(wav_path, np.zeros(800, dtype=np.float32), 24000)
            with wave.open(str(wav_path), "rb") as w:
                meta = (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes())
                self.assertEqual(meta, (1, 2, 24000, 800))


if __name__ == "__main__":
    unittest.main()
