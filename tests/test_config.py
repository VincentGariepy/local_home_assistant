from __future__ import annotations

import tempfile
import unittest
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from core.config import (
    AddressesConfig,
    AppConfig,
    WakeWordEntry,
    load_addresses,
    load_config,
    load_prompts,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestConfigLoading(unittest.TestCase):
    def test_load_defaults(self) -> None:
        cfg = load_config()
        self.assertIsInstance(cfg, AppConfig)
        self.assertEqual(cfg.audio.device_name_match, "ReSpeaker Lite")
        self.assertEqual(
            (cfg.audio.sample_rate, cfg.audio.channels, cfg.audio.capture_channel), (16000, 2, 0)
        )
        self.assertEqual(
            {(e.name, e.tone) for e in cfg.wake_words.entries},
            {("hey_jarvis_v0.1", "neutral"), ("hey_babe", "sassy")},
        )
        self.assertEqual(cfg.stt.model_arch, "SMALL_STREAMING")
        self.assertEqual((cfg.llm.model_name, cfg.llm.context_limit), ("LFM3-1.7B", 4096))
        self.assertEqual(
            (cfg.gemini.model_name, cfg.gemini.thinking_level), ("gemini-helium", "LOW")
        )
        self.assertEqual((cfg.tts.engine, cfg.search.provider), ("ptts", "brave"))

        prompts = load_prompts()
        self.assertIn("Quebec", prompts.system_prompt("neutral"))
        self.assertIn("sassy", prompts.system_prompt("sassy").lower())
        self.assertGreaterEqual(len(prompts.sassy_few_shot), 2)
        self.assertTrue(prompts.greetings.for_tone("neutral"))
        self.assertTrue(prompts.greetings.for_tone("sassy"))

    def test_addresses_resolve_nicknames_aliases_and_nfd(self) -> None:
        addr = load_addresses(REPO_ROOT / "config/addresses.example.yaml")
        home = "123 Rue Sainte-Catherine Ouest, Montreal, QC"
        work = "1000 Rue de la Gauchetiere Ouest, Montreal, QC"
        self.assertEqual(addr.resolve("home_address"), home)
        self.assertEqual(addr.resolve("Home"), home)
        self.assertEqual(addr.resolve("  HOME   Address "), home)
        self.assertEqual(addr.resolve("work"), work)
        self.assertEqual(addr.resolve("500 Decarry Blvd, Long  Way"), "500 Décarie Blvd, Longueuil")
        self.assertEqual(addr.resolve("belong way"), "belong way")
        self.assertEqual(addr.resolve("   "), "")

        custom = AddressesConfig(
            locations={
                "home": "10 Rue Peel, Montreal, QC",
                "Décarie": "200 Boul Décarie, Montreal, QC",
            },
            phonetic_aliases={
                "st catherine": "Sainte-Catherine",
                "catherine": "Sainte-Catherine",
                "de\u0301carry": "Décarie",
            },
        )
        self.assertEqual(custom.resolve("home_address"), "10 Rue Peel, Montreal, QC")
        self.assertEqual(custom.resolve("st catherine"), "Sainte-Catherine")
        self.assertEqual(custom.resolve("De\u0301carry"), "200 Boul Décarie, Montreal, QC")
        self.assertEqual(custom.resolve("De\u0301carie"), "200 Boul Décarie, Montreal, QC")

    def test_addresses_omitted_or_null_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p1 = Path(tmp) / "omitted.yaml"
            p1.write_text("locations:\n  home_address: '1 Rue A'\n", encoding="utf-8")
            self.assertEqual(load_addresses(p1).resolve("home"), "1 Rue A")

            p2 = Path(tmp) / "null.yaml"
            p2.write_text(
                "locations:\n  home_address: '1 Rue A'\nphonetic_aliases: null\n", encoding="utf-8"
            )
            self.assertEqual(load_addresses(p2).resolve("Main St"), "Main St")


class TestConfigValidation(unittest.TestCase):
    def test_yaml_errors_and_unknown_keys_rejected(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_config(Path("/nonexistent/settings.yaml"))
        base = (REPO_ROOT / "config/settings.yaml").read_text(encoding="utf-8")
        cases: tuple[tuple[str, str, type[Exception]], ...] = (
            ("missing", "audio: {}\n", KeyError),
            ("bool", base.replace("channels: 2", "channels: true"), TypeError),
            ("nan", base.replace("temperature: 0.7", "temperature: .nan"), ValueError),
            ("top_extra", base + "\nextra_section: {}\n", ValueError),
            ("nested_extra", base.replace("max_results: 3", "max_results: 3\n  x: 1"), ValueError),
            ("voice_extra", base.replace('sassy: "Zoey"', 'sassy: "Zoey"\n    x: "Y"'), ValueError),
            ("ww", base.replace('tone: "sassy"', 'name: "x"\n      tone: "sassy"'), ValueError),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for name, mutated, exc in cases:
                p = Path(tmp) / f"{name}.yaml"
                p.write_text(mutated, encoding="utf-8")
                with self.subTest(case=name), self.assertRaises(exc):
                    load_config(p)

            bp = Path(tmp) / "prompts.yaml"
            bp.write_text(
                (REPO_ROOT / "config/prompts.yaml").read_text(encoding="utf-8") + "\nextra: 1\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_prompts(bp)

            ba = Path(tmp) / "addr.yaml"
            ba.write_text("locations:\n  home: '1 A'\nextra: 1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_addresses(ba)

    def test_invariants_fail_fast(self) -> None:
        cfg, prompts = load_config(), load_prompts()
        builders: list[tuple[str, Callable[[], object]]] = [
            ("sample_rate", lambda: replace(cfg.audio, sample_rate=44100)),
            ("chunk_samples", lambda: replace(cfg.audio, chunk_samples=1000)),
            ("capture_channel", lambda: replace(cfg.audio, capture_channel=2)),
            ("stt_max_s", lambda: replace(cfg.stt, max_utterance_seconds=20.0)),
            ("tts_clause", lambda: replace(cfg.tts, max_clause_chars=200)),
            ("evict_chunk", lambda: replace(cfg.session, evict_turn_chunk=6)),
            ("tier3_budget", lambda: replace(cfg.llm, tier3_thinking_budget=600)),
            ("gem_lvl", lambda: replace(cfg.gemini, thinking_level="X")),  # type: ignore[arg-type]
            ("onnx_ext", lambda: WakeWordEntry("hey_babe", "sassy", 0.5, "m.bin")),
            ("ctx", lambda: replace(cfg, session=replace(cfg.session, max_history_tokens=3900))),
            ("tone_note", lambda: replace(prompts, tone_switch_note="Switch to {tone} {extra}")),
        ]
        for label, build in builders:
            with self.subTest(invariant=label), self.assertRaises(ValueError):
                build()


if __name__ == "__main__":
    unittest.main()
