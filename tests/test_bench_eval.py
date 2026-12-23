from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchmarks._common import (
    DEFAULT_LOCATION_KEYS,
    build_system_prompt,
    merge_tool_args,
    saved_location_keys,
)
from benchmarks._eval import (
    ContainsArg,
    ExpectedArgValue,
    canonical_call_signature,
    check_tool_args,
    load_eval_cases,
)
from core.config import load_config, load_prompts

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestBenchEval(unittest.TestCase):
    def test_merge_tool_args_defaults_and_nulls(self) -> None:
        self.assertEqual(
            merge_tool_args("get_weather", "{}"),
            {"kind": "current", "location": "home_address", "days": 3},
        )
        self.assertEqual(
            merge_tool_args("get_weather", '{"kind": "daily", "location": null, "days": 5}'),
            {"kind": "daily", "location": "home_address", "days": 5},
        )
        self.assertEqual(
            merge_tool_args("get_route", '{"destination": null}'),
            {"origin": "home_address", "destination": None},
        )
        self.assertIsNone(merge_tool_args("get_weather", "{broken"))
        self.assertIsNone(merge_tool_args("get_weather", '["not", "a", "dict"]'))
        self.assertEqual(
            canonical_call_signature("get_weather", "{}"),
            canonical_call_signature("get_weather", '{"kind": "current", "location": null}'),
        )

    def test_check_tool_args(self) -> None:
        weather_exp: dict[str, ExpectedArgValue] = {"kind": "current", "location": "home_address"}
        self.assertIsNone(check_tool_args("get_weather", "{}", weather_exp))
        self.assertIsNone(check_tool_args("get_weather", '{"location": null}', weather_exp))
        route_exp: dict[str, ExpectedArgValue] = {
            "origin": "home_address", "destination": ContainsArg(("biodome",)),
        }
        self.assertIsNone(
            check_tool_args("get_route", '{"destination": "Montréal Biodôme"}', route_exp)
        )
        self.assertIsNotNone(check_tool_args("get_route", '{"destination": null}', route_exp))
        self.assertEqual(check_tool_args("get_route", "{}"), "missing destination")
        self.assertIsNotNone(check_tool_args("get_weather", '{"kind": "bogus"}'))
        self.assertEqual(check_tool_args("get_weather", '{"days": "three"}'), "days='three'!=int")
        self.assertEqual(
            check_tool_args("get_weather", '{"city": "Montreal"}', weather_exp), "extra args=city"
        )
        calc_exp: dict[str, ExpectedArgValue] = {"expression": ContainsArg(("73.4", "18"))}
        self.assertIsNone(check_tool_args("calculate", '{"expression": "73.40 * 0.18"}', calc_exp))
        self.assertIsNotNone(
            check_tool_args("calculate", '{"expression": "73.40 * 18%"}', calc_exp)
        )
        pasta_exp: dict[str, ExpectedArgValue] = {"name": ContainsArg(("pasta",))}
        for payload in (
            '{"name": "Pasta timer", "minutes": 10}',
            '{"name": "pasta", "seconds": 600}',
            '{"name": "pasta", "minutes": 9, "seconds": 60}',
        ):
            self.assertIsNone(check_tool_args("add_timer", payload, pasta_exp, 600))
        self.assertEqual(check_tool_args("get_weather", "{bad", weather_exp), "invalid json args")
        self.assertEqual(
            check_tool_args("get_weather", '{"location": "Montreal"}', weather_exp),
            "location='Montreal'!=home_address",
        )
        for bad_timer in (
            '{"name": "p", "minutes": 5}',
            '{"name": "p", "minutes": -10, "seconds": 1200}',
            '{"name": "p", "minutes": true}',
        ):
            self.assertIsNotNone(check_tool_args("add_timer", bad_timer, {}, 600))
        self.assertIsNotNone(check_tool_args("get_weather", '{"days": true}', {"days": 1}))
        with self.assertRaises(ValueError):
            check_tool_args("get_weather", "{}", {}, expected_duration_seconds=60)

    def test_system_prompt_and_saved_location_keys(self) -> None:
        cfg, prompts = load_config(), load_prompts()
        self.assertNotIn("Saved location keys", build_system_prompt(prompts, "neutral"))
        prompt = build_system_prompt(prompts, "neutral", location_keys=DEFAULT_LOCATION_KEYS)
        self.assertIn("home_address, chantal_address, olivia_address", prompt)
        self.assertEqual(saved_location_keys(cfg.addresses, environ={}), DEFAULT_LOCATION_KEYS)
        self.assertEqual(
            saved_location_keys(cfg.addresses, environ={"GOOGLE_API_HOME_ADDRESS": "2 Rue B"}),
            DEFAULT_LOCATION_KEYS,
        )
        env = {"GOOGLE_API_CHANTAL_ADDRESS": "1 Rue A", "GOOGLE_API_HOME_ADDRESS": "2 Rue B"}
        self.assertEqual(
            saved_location_keys(cfg.addresses, environ=env),
            ("home_address", "chantal_address", "gilles_address", "olivia_address"),
        )

    def test_load_eval_cases(self) -> None:
        by_id = {c.case_id: c for c in load_eval_cases(REPO_ROOT / "benchmarks/prompts_eval.yaml")}
        w_exp = dict(by_id["tool_weather"].expected_args)
        self.assertEqual(w_exp, {"kind": "current", "location": "home_address"})
        bio_dest = by_id["tool_route_biodome"].expected_args["destination"]
        self.assertEqual(bio_dest, ContainsArg(("biodome",)))
        self.assertEqual(by_id["tool_route_person"].expected_args["destination"], "chantal_address")
        calc_expr = by_id["tool_calculate"].expected_args["expression"]
        self.assertEqual(calc_expr, ContainsArg(("73.4", "18")))
        self.assertEqual(by_id["tool_timer_add"].expected_duration_seconds, 600)
        f_weather = dict(by_id["multi_turn_weather"].followup_expected_args)
        self.assertEqual(f_weather, {"kind": "daily", "location": "home_address"})
        q_dest = by_id["multi_turn_pronoun_route"].followup_expected_args["destination"]
        self.assertEqual(q_dest, ContainsArg(("quebec",)))
        invalid_specs = (
            "group: direct_tool, expected_tool: get_route, expected_args: {destination: {bad: 1}}",
            "group: abstention, expected_tool: null, expected_args: {kind: current}",
            "group: direct_tool, expected_tool: nonexistent",
            "group: direct_tool, expected_tool: get_weather, expected_duration_seconds: 60",
            "group: error_recovery, expected_tool: null",
            "group: tone, expected_tool: null, followup_tone: sassy",
        )
        with tempfile.TemporaryDirectory() as tmp:
            for idx, spec in enumerate(invalid_specs):
                bad = Path(tmp) / f"bad_{idx}.yaml"
                bad.write_text(f"cases:\n  - {{id: c{idx}, prompt: p, {spec}}}\n", encoding="utf-8")
                with self.subTest(bad_idx=idx), self.assertRaises(ValueError):
                    load_eval_cases(bad)
