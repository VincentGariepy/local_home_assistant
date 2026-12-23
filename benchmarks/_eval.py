from __future__ import annotations

import ast
import json
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, get_args

import yaml

from benchmarks._common import (
    JsonMap,
    as_int,
    as_map,
    merge_tool_args,
    parse_literal,
    tool_allowed_args,
    tool_names,
    tool_parameters,
)
from core.config import Tone

EvalGroup = Literal[
    "direct_tool", "abstention", "multi_turn", "error_recovery", "tone", "tier3_thinking"
]
_EVAL_GROUPS: tuple[EvalGroup, ...] = get_args(EvalGroup)
_TONES: tuple[Tone, ...] = get_args(Tone)
_ALLOWED_CASE_KEYS = frozenset({
    "id", "group", "prompt", "tone", "expected_tool", "expected_args",
    "expected_duration_seconds", "thinking", "synthetic_tool_result",
    "followup_prompt", "followup_expected_tool", "followup_expected_args", "followup_tone",
})


@dataclass(frozen=True, slots=True)
class ContainsArg:
    substrings: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.substrings or any(not part.strip() for part in self.substrings):
            raise ValueError("ContainsArg requires non-empty substrings")


ExpectedArgValue = str | int | bool | ContainsArg
EMPTY_ARGS: Mapping[str, ExpectedArgValue] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class EvalCase:
    case_id: str
    group: EvalGroup
    prompt: str
    tone: Tone
    expected_tool: str | None
    expected_args: Mapping[str, ExpectedArgValue]
    expected_duration_seconds: int | None
    thinking: bool
    synthetic_tool_result: str | None
    followup_prompt: str | None
    followup_expected_tool: str | None
    followup_expected_args: Mapping[str, ExpectedArgValue]
    followup_tone: Tone | None


def _optional_str(item: JsonMap, key: str, prefix: str) -> str | None:
    value = item.get(key)
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f"{prefix}.{key} must be str or null, got {type(value).__name__}")


def _optional_pos_int(item: JsonMap, key: str, prefix: str) -> int | None:
    value = item.get(key)
    if value is None:
        return None
    parsed = as_int(value)
    if parsed is None or parsed <= 0:
        raise ValueError(f"{prefix}.{key} must be a positive int, got {value!r}")
    return parsed


def _parse_contains(value: dict[object, object], label: str) -> ContainsArg:
    if set(value) != {"contains"}:
        raise ValueError(f"{label} matcher must have only key 'contains'")
    raw = value["contains"]
    if isinstance(raw, str):
        return ContainsArg((raw,))
    if isinstance(raw, list) and all(isinstance(part, str) for part in raw):
        return ContainsArg(tuple(raw))
    raise ValueError(f"{label}.contains must be a non-empty str or list[str]")


def _parse_expected_args(raw: object, label: str) -> Mapping[str, ExpectedArgValue]:
    if raw is None:
        return EMPTY_ARGS
    if not isinstance(raw, dict):
        raise TypeError(f"{label} must be a mapping")
    parsed: dict[str, ExpectedArgValue] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key.strip():
            raise TypeError(f"{label} keys must be non-empty strings")
        if isinstance(value, dict):
            parsed[key] = _parse_contains(value, f"{label}.{key}")
        elif isinstance(value, (str, int, bool)):
            parsed[key] = value
        else:
            raise TypeError(f"{label}.{key} must be str, int, bool, or {{contains: ...}}")
    return MappingProxyType(parsed)


def _validate_tool_spec(
    tool_name: str | None,
    expected_args: Mapping[str, ExpectedArgValue],
    known_tools: frozenset[str],
    label: str,
) -> None:
    if tool_name is None:
        if expected_args:
            raise ValueError(f"{label}: expected args require an expected tool")
        return
    if tool_name not in known_tools:
        raise ValueError(f"{label}: unknown tool {tool_name!r}")
    if unknown := sorted(set(expected_args) - tool_allowed_args(tool_name)):
        raise ValueError(f"{label}: unknown args for {tool_name}: {unknown}")


def _parse_case(entry: object, index: int, known_tools: frozenset[str]) -> EvalCase:
    prefix = f"cases[{index}]"
    if not isinstance(entry, dict) or not all(isinstance(key, str) for key in entry):
        raise TypeError(f"{prefix} must be a string-keyed mapping")
    item: JsonMap = dict(entry)
    if unknown := set(item) - _ALLOWED_CASE_KEYS:
        raise ValueError(f"{prefix} has unknown keys: {sorted(unknown)}")
    case_id = item.get("id")
    prompt = item.get("prompt")
    if not isinstance(case_id, str) or not isinstance(prompt, str):
        raise TypeError(f"{prefix}: 'id' and 'prompt' must be strings")
    thinking = item.get("thinking", False)
    if not isinstance(thinking, bool):
        raise TypeError(f"{prefix}.thinking must be a bool")

    group = parse_literal(item.get("group"), _EVAL_GROUPS, f"{prefix}.group")
    expected_tool = _optional_str(item, "expected_tool", prefix)
    expected_args = _parse_expected_args(item.get("expected_args"), f"{prefix}.expected_args")
    expected_duration = _optional_pos_int(item, "expected_duration_seconds", prefix)
    followup_tool = _optional_str(item, "followup_expected_tool", prefix)
    followup_args = _parse_expected_args(
        item.get("followup_expected_args"), f"{prefix}.followup_expected_args"
    )
    _validate_tool_spec(expected_tool, expected_args, known_tools, prefix)
    _validate_tool_spec(followup_tool, followup_args, known_tools, f"{prefix}.followup")
    if expected_duration is not None and expected_tool != "add_timer":
        raise ValueError(f"{prefix}: expected_duration_seconds requires expected_tool='add_timer'")
    if group == "error_recovery" and expected_tool is None:
        raise ValueError(f"{prefix}: error_recovery group requires expected_tool")

    followup_prompt = _optional_str(item, "followup_prompt", prefix)
    raw_followup_tone = item.get("followup_tone")
    followup_tone = (
        parse_literal(raw_followup_tone, _TONES, f"{prefix}.followup_tone")
        if raw_followup_tone is not None
        else None
    )
    if followup_prompt is None and (
        followup_tool is not None or followup_tone is not None or followup_args
    ):
        raise ValueError(f"{prefix}: followup_* fields require followup_prompt")
    return EvalCase(
        case_id=case_id,
        group=group,
        prompt=prompt,
        tone=parse_literal(item.get("tone", "neutral"), _TONES, f"{prefix}.tone"),
        expected_tool=expected_tool,
        expected_args=expected_args,
        expected_duration_seconds=expected_duration,
        thinking=thinking,
        synthetic_tool_result=_optional_str(item, "synthetic_tool_result", prefix),
        followup_prompt=followup_prompt,
        followup_expected_tool=followup_tool,
        followup_expected_args=followup_args,
        followup_tone=followup_tone,
    )


def load_eval_cases(path: Path) -> tuple[EvalCase, ...]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list) or not raw["cases"]:
        raise ValueError(f"{path} must contain a non-empty top-level 'cases' list")
    known_tools = tool_names()
    return tuple(_parse_case(entry, index, known_tools) for index, entry in enumerate(raw["cases"]))


def _fold_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).casefold()


def _check_schema_args(merged: JsonMap, tool_name: str) -> str | None:
    props, required = tool_parameters(tool_name)
    if extra := sorted(set(merged) - set(props)):
        return f"extra args={','.join(extra)}"
    for req_key in sorted(required):
        if merged.get(req_key) is None:
            return f"missing {req_key}"
    for key, value in merged.items():
        spec = as_map(props.get(key))
        schema_type = spec.get("type")
        if schema_type == "string" and not isinstance(value, str):
            return f"{key}={value!r}!=str"
        if schema_type == "integer" and as_int(value) is None:
            return f"{key}={value!r}!=int"
        enum_vals = spec.get("enum")
        if isinstance(enum_vals, list) and value not in enum_vals:
            return f"{key}={value!r} not in {enum_vals}"
    return None


def check_tool_args(
    tool_name: str,
    raw_arguments: str,
    expected_args: Mapping[str, ExpectedArgValue] = EMPTY_ARGS,
    expected_duration_seconds: int | None = None,
) -> str | None:
    if expected_duration_seconds is not None and tool_name != "add_timer":
        raise ValueError("expected_duration_seconds is only valid for add_timer")
    merged = merge_tool_args(tool_name, raw_arguments)
    if merged is None:
        return "invalid json args"
    if (schema_err := _check_schema_args(merged, tool_name)) is not None:
        return schema_err
    for key, expected in expected_args.items():
        if key not in merged:
            return f"missing {key}"
        actual = merged[key]
        if isinstance(expected, ContainsArg):
            if not isinstance(actual, str):
                return f"{key}={actual!r}!~{expected.substrings[0]}"
            folded = _fold_text(actual)
            for sub in expected.substrings:
                if _fold_text(sub) not in folded:
                    return f"{key}={actual!r}!~{sub}"
        elif isinstance(expected, str):
            if not isinstance(actual, str) or _fold_text(actual) != _fold_text(expected):
                return f"{key}={actual!r}!={expected}"
        elif isinstance(expected, bool):
            if not isinstance(actual, bool) or actual != expected:
                return f"{key}={actual!r}!={expected}"
        elif as_int(actual) != expected:
            return f"{key}={actual!r}!={expected}"
    if tool_name == "calculate":
        expr = merged.get("expression")
        if not isinstance(expr, str) or not expr.strip():
            return f"invalid expr={expr!r}"
        try:
            ast.parse(expr, mode="eval")
        except SyntaxError:
            return f"bad expr syntax={expr!r}"
    if expected_duration_seconds is not None:
        hours = as_int(merged.get("hours"))
        minutes = as_int(merged.get("minutes"))
        seconds = as_int(merged.get("seconds"))
        if hours is None or minutes is None or seconds is None or min(hours, minutes, seconds) < 0:
            return (
                f"bad duration h={merged.get('hours')!r} "
                f"m={merged.get('minutes')!r} s={merged.get('seconds')!r}"
            )
        total = hours * 3600 + minutes * 60 + seconds
        if total != expected_duration_seconds:
            return f"duration={total}s!={expected_duration_seconds}s"
    return None


def canonical_call_signature(name: str, arguments: str) -> tuple[str, str]:
    merged = merge_tool_args(name, arguments)
    if merged is None:
        return (name, arguments.strip())
    return (name, json.dumps(merged, sort_keys=True))
