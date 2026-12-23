from __future__ import annotations

import math
import tempfile
import unittest
import wave
from pathlib import Path
from types import MappingProxyType
from typing import cast

import numpy as np

from audio import pcm
from audio.tts import KokoroEngine, PttsEngine, create_tts_engine
from core.config import Tone, TTSConfig
from scripts import pack_kokoro_voices as pack


class _FakePyAudio:
    def __init__(self, devices: list[dict[str, object]]) -> None:
        self._devices = devices

    def get_device_count(self) -> int:
        return len(self._devices)

    def get_device_info_by_index(self, device_index: int) -> dict[str, object]:
        return self._devices[device_index]


class _FailingStopStream:
    def __init__(self) -> None:
        self.closed = False

    def read(self, num_frames: int, exception_on_overflow: bool = True) -> bytes:
        return b""

    def write(self, frames: bytes) -> None:
        pass

    def get_read_available(self) -> int:
        return 0

    def start_stream(self) -> None:
        pass

    def stop_stream(self) -> None:
        raise OSError("usb disconnect")

    def close(self) -> None:
        self.closed = True


class _FakeAudioHost(_FakePyAudio):
    def __init__(self, stream: pcm.AudioStream) -> None:
        super().__init__([])
        self._stream = stream

    def open(
        self,
        *,
        format: int,
        channels: int,
        rate: int,
        input: bool = False,
        output: bool = False,
        input_device_index: int | None = None,
        output_device_index: int | None = None,
        frames_per_buffer: int = 1024,
    ) -> pcm.AudioStream:
        return self._stream

    def terminate(self) -> None:
        pass


class TestPackKokoroVoices(unittest.TestCase):
    def test_roundtrip_and_cli_blend_append(self) -> None:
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

    def test_invalid_bin_and_weights_rejected(self) -> None:
        voices = np.stack([
            np.full(pack.VOICE_SHAPE, 2.0, np.float32),
            np.full(pack.VOICE_SHAPE, 6.0, np.float32),
        ], axis=0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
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


class TestAudioPcm(unittest.TestCase):
    def test_to_stereo_int16_clamps_and_handles_non_finite(self) -> None:
        samples = np.array([-1.5, -1.0, math.nan, 0.5, math.inf, -math.inf], dtype=np.float32)
        stereo = np.frombuffer(pcm.to_stereo_int16(samples), dtype="<i2").reshape(-1, 2)
        expected = np.array([-32767, -32767, 0, 16384, 32767, -32767], dtype="<i2")
        self.assertTrue(np.array_equal(stereo[:, 0], expected))
        self.assertTrue(np.array_equal(stereo[:, 1], expected))
        self.assertEqual(pcm.to_stereo_int16(np.empty(0, dtype=np.float32)), b"")

    def test_resample_stream_to_stereo_s16(self) -> None:
        chunks = [np.full(2400, 0.25, dtype=np.float32) for _ in range(10)]
        bufs = list(pcm.resample_stream_to_stereo_s16(chunks, 24000, 16000, 200))
        self.assertEqual(bufs[-1], bytes(3200 * 4))
        self.assertEqual(sum(len(b) for b in bufs[:-1]) // 4, 16000)
        direct = list(
            pcm.resample_stream_to_stereo_s16([np.full(160, 0.5, np.float32)], 16000, 16000, 0)
        )
        self.assertEqual((len(direct), len(direct[0])), (1, 160 * 4))

    def test_extract_channel_s16_and_validation(self) -> None:
        interleaved = np.array([10, -10, 20, -20, 30, -30], dtype="<i2").tobytes()
        self.assertTrue(
            np.array_equal(pcm.extract_channel_s16(interleaved, 2, 0), np.array([10, 20, 30]))
        )
        self.assertTrue(
            np.array_equal(pcm.extract_channel_s16(interleaved, 2, 1), np.array([-10, -20, -30]))
        )
        self.assertEqual(pcm.extract_channel_s16(b"", 2, 0).size, 0)
        for bad_ch, bad_idx in ((0, 0), (-1, 0), (2, -1), (2, 2)):
            with (
                self.subTest(channels=bad_ch, capture_channel=bad_idx),
                self.assertRaises(ValueError),
            ):
                pcm.extract_channel_s16(interleaved, bad_ch, bad_idx)
        misaligned = np.array([10, 20, 30], dtype="<i2").tobytes()
        with self.assertRaises(ValueError):
            pcm.extract_channel_s16(misaligned, 2, 0)
        with self.assertRaises(ValueError):
            pcm.extract_channel_s16(b"\x01\x02\x03", 1, 0)

    def test_find_device_index(self) -> None:
        pa = _FakePyAudio([
            {"name": "Built-in HDMI", "maxInputChannels": True, "maxOutputChannels": 2},
            {"name": "ReSpeaker Lite: USB Audio", "maxInputChannels": 2, "maxOutputChannels": 2},
        ])
        idx = pcm.find_device_index(pa, "respeaker lite", require_input=True, require_output=True)
        self.assertEqual(idx, 1)
        with self.assertRaisesRegex(RuntimeError, "Built-in HDMI"):
            pcm.find_device_index(pa, "Built-in HDMI", require_input=True)
        with self.assertRaisesRegex(RuntimeError, "ReSpeaker Lite"):
            pcm.find_device_index(pa, "Missing Mic")

    def test_wav_write_load_roundtrip_and_non_16bit_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mono_path = root / "mono.wav"
            samples = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
            pcm.write_wav_mono_s16(mono_path, samples, 16000)
            loaded, sr = pcm.load_wav_mono_f32(mono_path)
            self.assertEqual(sr, 16000)
            self.assertTrue(np.allclose(loaded, samples, atol=1e-4))

            bad_wav = root / "8bit.wav"
            with wave.open(str(bad_wav), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(1)
                w.setframerate(16000)
                w.writeframes(b"\x80\x80\x80\x80")
            with self.assertRaisesRegex(ValueError, "16-bit"):
                pcm.load_wav_mono_f32(bad_wav)

    def test_open_audio_stream_closes_when_stop_raises(self) -> None:
        stream = _FailingStopStream()
        host = _FakeAudioHost(stream)
        with self.assertRaises(OSError), pcm.open_audio_stream(
            host, 0, 16000, 2, is_input=True
        ):
            pass
        self.assertTrue(stream.closed)


class TestTTSValidation(unittest.TestCase):
    def test_create_tts_engine_unsupported_piper_raises(self) -> None:
        piper_cfg = TTSConfig(
            engine="piper",
            max_clause_chars=150,
            num_threads=1,
            output_sample_rate=24000,
            voices=MappingProxyType({"neutral": "Freya", "sassy": "Zoey"}),
        )
        with self.assertRaisesRegex(ValueError, "Unsupported TTS engine"):
            create_tts_engine(piper_cfg)

    def test_create_tts_engine_kokoro_sids_parsing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            valid_cfg = TTSConfig(
                engine="kokoro",
                max_clause_chars=150,
                num_threads=2,
                output_sample_rate=24000,
                voices=MappingProxyType({"neutral": "0", "sassy": "1"}),
            )
            # Valid integer strings parse cleanly and proceed to model-dir check
            with self.assertRaises(FileNotFoundError):
                create_tts_engine(valid_cfg, kokoro_dir=Path(tmp))

            bad_cases: tuple[dict[Tone, str], ...] = (
                {"neutral": "Freya", "sassy": "1"},
                {"neutral": "0", "sassy": "-1"},
            )
            for bad_voices in bad_cases:
                bad_cfg = TTSConfig(
                    engine="kokoro",
                    max_clause_chars=150,
                    num_threads=2,
                    output_sample_rate=24000,
                    voices=MappingProxyType(bad_voices),
                )
                with self.subTest(voices=bad_voices), self.assertRaises(ValueError):
                    create_tts_engine(bad_cfg, kokoro_dir=Path(tmp))

    def test_engine_init_validation(self) -> None:
        with self.assertRaises(ValueError):
            PttsEngine({"neutral": "Freya", "sassy": "Zoey"}, num_threads=0)
        with self.assertRaises(ValueError):
            PttsEngine({"neutral": "Freya", "sassy": "   "}, num_threads=1)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                KokoroEngine(Path(tmp), {"neutral": 0, "sassy": -1}, num_threads=1)
            with self.assertRaises(ValueError):
                KokoroEngine(
                    Path(tmp),
                    {"neutral": cast(int, True), "sassy": 1},
                    num_threads=1,
                )
            with self.assertRaises(FileNotFoundError):
                KokoroEngine(Path(tmp), {"neutral": 0, "sassy": 1}, num_threads=1)


if __name__ == "__main__":
    unittest.main()
