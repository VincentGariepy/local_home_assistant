from __future__ import annotations

import re
import tempfile
import unittest
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from core.config import (
    AddressesConfig,
    AddressesSettingsConfig,
    AppConfig,
    WakeWordEntry,
    WebConfig,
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
            (cfg.gemini.model_name, cfg.gemini.thinking_level, cfg.gemini.temperature),
            ("gemini-helium", "LOW", 0.5),
        )
        self.assertEqual((cfg.tts.engine, cfg.search.provider), ("ptts", "brave"))
        self.assertEqual(
            (cfg.addresses.env_prefix, cfg.addresses.env_suffix),
            ("GOOGLE_API_", "_ADDRESS"),
        )
        self.assertEqual(dict(cfg.addresses.shared_aliases), {"gilles_address": "chantal_address"})
        self.assertEqual(
            cfg.web,
            WebConfig(
                enabled=True,
                host="127.0.0.1",
                port=8090,
                session_id="web",
                max_message_chars=4000,
            ),
        )

        prompts = load_prompts()
        self.assertIn("Quebec", prompts.base_system)
        self.assertNotIn("sassy", prompts.base_system.lower())
        self.assertEqual(
            prompts.system_prompt("neutral"), f"{prompts.base_system}\n{prompts.system['neutral']}"
        )
        self.assertIn("Quebec", prompts.system_prompt("neutral"))
        self.assertIn("sassy", prompts.system_prompt("sassy").lower())
        self.assertEqual(len(prompts.sassy_few_shot), 2)
        self.assertTrue(prompts.greetings.for_tone("neutral"))
        self.assertTrue(prompts.greetings.for_tone("sassy"))

    def test_load_addresses_from_env_and_shared_aliases(self) -> None:
        settings = load_config().addresses
        home = "123 Rue Sainte-Catherine Ouest, Montreal, QC"
        chantal = "42 Rue Principale, Longueuil, QC"
        addr = load_addresses(
            settings,
            environ={
                "GOOGLE_API_HOME_ADDRESS": f"  {home}  ",
                "GOOGLE_API_CHANTAL_ADDRESS": chantal,
                "GOOGLE_API_WORK_ADDRESS": "   ",
                "GOOGLE_API__ADDRESS": "ignored",
                "GOOGLE_API_KEY": "secret",
                "OTHER_HOME_ADDRESS": "ignored",
            },
        )
        self.assertEqual(
            dict(addr.locations),
            {"home_address": home, "chantal_address": chantal, "gilles_address": chantal},
        )
        self.assertEqual(addr.resolve("home_address"), home)
        self.assertEqual(addr.resolve("Home"), home)
        self.assertEqual(addr.resolve("  HOME   Address "), home)
        self.assertEqual(addr.resolve("chantal"), chantal)
        self.assertEqual(addr.resolve("gilles"), chantal)
        self.assertEqual(addr.resolve("  Gilles Address "), chantal)
        self.assertEqual(addr.resolve("  500 Main St, Montreal  "), "500 Main St, Montreal")
        self.assertEqual(addr.resolve("   "), "")

        missing_target = load_addresses(settings, environ={"GOOGLE_API_HOME_ADDRESS": home})
        self.assertEqual(dict(missing_target.locations), {"home_address": home})
        self.assertEqual(missing_target.resolve("gilles"), "gilles")

        override = load_addresses(
            settings,
            environ={
                "GOOGLE_API_CHANTAL_ADDRESS": chantal,
                "GOOGLE_API_GILLES_ADDRESS": "99 Rue Neuve, Montreal, QC",
            },
        )
        self.assertEqual(override.resolve("gilles"), "99 Rue Neuve, Montreal, QC")
        self.assertEqual(override.resolve("chantal"), chantal)

    def test_addresses_symmetric_lookup_and_nfd(self) -> None:
        custom = AddressesConfig(
            locations={
                "home": "10 Rue Peel, Montreal, QC",
                "Décarie": "200 Boul De\u0301carie, Montreal, QC",
            }
        )
        self.assertEqual(custom.resolve("home_address"), "10 Rue Peel, Montreal, QC")
        self.assertEqual(custom.resolve("  Home  Address "), "10 Rue Peel, Montreal, QC")
        self.assertEqual(custom.resolve("De\u0301carie"), "200 Boul Décarie, Montreal, QC")
        self.assertEqual(custom.resolve("De\u0301carie_address"), "200 Boul Décarie, Montreal, QC")
        self.assertEqual(custom.resolve("_address"), "_address")


class TestConfigValidation(unittest.TestCase):
    def test_yaml_errors_and_unknown_keys_rejected(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_config(Path("/nonexistent/settings.yaml"))
        base = (REPO_ROOT / "config/settings.yaml").read_text(encoding="utf-8")
        cases: tuple[tuple[str, str, type[Exception]], ...] = (
            ("missing", "audio: {}\n", KeyError),
            ("bool", base.replace("channels: 2", "channels: true"), TypeError),
            ("web_enabled_str", base.replace("enabled: true", 'enabled: "true"'), TypeError),
            ("web_port_bool", base.replace("port: 8090", "port: true"), TypeError),
            ("nan", re.sub(r"temperature: [\d.]+", "temperature: .nan", base, count=1), ValueError),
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
            ("base_system", lambda: replace(prompts, base_system="   ")),
            ("tone_note", lambda: replace(prompts, tone_switch_note="Switch to {tone} {extra}")),
            ("addr_prefix", lambda: AddressesSettingsConfig("  ", "_ADDRESS")),
            ("addr_alias", lambda: AddressesSettingsConfig("P_", "_S", {"a": "  "})),
            ("addr_empty", lambda: AddressesConfig(locations={"home": "  "})),
            ("web_host", lambda: replace(cfg.web, host="  ")),
            ("web_sid", lambda: replace(cfg.web, session_id="  ")),
            ("web_sid_chars", lambda: replace(cfg.web, session_id="bad id!")),
            ("web_sid_long", lambda: replace(cfg.web, session_id="a" * 65)),
            ("web_port_low", lambda: replace(cfg.web, port=0)),
            ("web_port_high", lambda: replace(cfg.web, port=65536)),
            ("web_port_bool", lambda: replace(cfg.web, port=True)),
            ("web_chars_zero", lambda: replace(cfg.web, max_message_chars=0)),
            ("web_chars_bool", lambda: replace(cfg.web, max_message_chars=True)),
        ]
        for label, build in builders:
            with self.subTest(invariant=label), self.assertRaises(ValueError):
                build()


if __name__ == "__main__":
    unittest.main()
