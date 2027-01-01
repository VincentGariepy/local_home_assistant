from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path

from core.config import (
    AddressesConfig,
    AddressesSettingsConfig,
    PromptsConfig,
    Tone,
    load_addresses,
)
from core.engine import build_dynamic_system_prompt as build_dynamic_system_prompt
from core.engine import build_static_system_prompt as _engine_build_static_system_prompt
from core.engine import build_system_prompt as _engine_build_system_prompt
from tools.calc_tool import CALCULATE_TOOL_SCHEMA
from tools.places_tools import GET_ROUTE_TOOL_SCHEMA
from tools.registry import JsonMap as JsonMap
from tools.registry import ToolSchema
from tools.search_tool import WEB_SEARCH_TOOL_SCHEMA
from tools.session_tools import END_CHAT_TOOL_SCHEMA, GET_TIME_TOOL_SCHEMA
from tools.timer_tool import TIMER_TOOL_SCHEMAS
from tools.weather_tools import GET_WEATHER_TOOL_SCHEMA

DEFAULT_LOCATION_KEYS: tuple[str, ...] = (
    "home_address", "chantal_address", "olivia_address",
)

ALL_TOOL_SCHEMAS: tuple[ToolSchema, ...] = (
    *TIMER_TOOL_SCHEMAS,
    GET_WEATHER_TOOL_SCHEMA,
    GET_ROUTE_TOOL_SCHEMA,
    WEB_SEARCH_TOOL_SCHEMA,
    CALCULATE_TOOL_SCHEMA,
    END_CHAT_TOOL_SCHEMA,
    GET_TIME_TOOL_SCHEMA,
)
TOOLS: tuple[JsonMap, ...] = tuple(s.to_openai_schema() for s in ALL_TOOL_SCHEMAS)
GEMINI_TOOL_DECLARATIONS: tuple[JsonMap, ...] = tuple(
    s.to_gemini_declaration() for s in ALL_TOOL_SCHEMAS
)


def parse_literal[T: str](value: object, allowed: tuple[T, ...], label: str) -> T:
    for option in allowed:
        if value == option:
            return option
    raise ValueError(f"{label} must be one of {allowed}, got {value!r}")


def as_map(value: object) -> JsonMap:
    return value if isinstance(value, dict) else {}


def as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def clip_preview(text: str, limit: int = 58) -> str:
    return text.replace("\n", " ").strip()[:limit]


def saved_location_keys(
    settings: AddressesSettingsConfig, environ: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    locations = load_addresses(settings, environ=environ).locations
    keys = set(DEFAULT_LOCATION_KEYS) | set(locations)
    return tuple(sorted(keys, key=lambda key: (key != "home_address", key)))


def build_static_system_prompt(
    prompts: PromptsConfig,
    location_keys: tuple[str, ...] = (),
) -> str:
    addresses = AddressesConfig(locations={key: key for key in location_keys})
    return _engine_build_static_system_prompt(prompts, addresses)


def build_system_prompt(
    prompts: PromptsConfig,
    tone: Tone,
    location_keys: tuple[str, ...] = (),
) -> str:
    addresses = AddressesConfig(locations={key: key for key in location_keys})
    return _engine_build_system_prompt(prompts, tone, addresses, today=date.today())


def tool_parameters(tool_name: str) -> tuple[JsonMap, frozenset[str]]:
    for tool in TOOLS:
        fn = as_map(tool.get("function"))
        if fn.get("name") == tool_name:
            params = as_map(fn.get("parameters"))
            props = as_map(params.get("properties"))
            raw_req = params.get("required")
            req = (
                frozenset(key for key in raw_req if isinstance(key, str))
                if isinstance(raw_req, list)
                else frozenset()
            )
            return props, req
    return {}, frozenset()


def tool_names() -> frozenset[str]:
    return frozenset(
        name
        for tool in TOOLS
        if isinstance(name := as_map(tool.get("function")).get("name"), str)
    )


def tool_allowed_args(tool_name: str) -> frozenset[str]:
    return frozenset(tool_parameters(tool_name)[0])


def tool_default_args(tool_name: str) -> JsonMap:
    return {
        key: prop["default"]
        for key, raw_prop in tool_parameters(tool_name)[0].items()
        if "default" in (prop := as_map(raw_prop))
    }


def merge_tool_args(tool_name: str, raw_arguments: str) -> JsonMap | None:
    try:
        parsed: object = json.loads(raw_arguments)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    defaults = tool_default_args(tool_name)
    merged: JsonMap = dict(defaults)
    for key, value in parsed.items():
        if value is None and key in defaults:
            continue
        merged[key] = value
    return merged


def read_memory_mb(pid: int | None = None) -> tuple[float, float]:
    status_path = Path(f"/proc/{'self' if pid is None else pid}/status")
    try:
        text = status_path.read_text(encoding="utf-8")
    except OSError:
        return (0.0, 0.0)
    vals = {
        parts[0]: float(parts[1]) / 1024.0
        for line in text.splitlines()
        if len(parts := line.split()) >= 2 and parts[0] in ("VmRSS:", "RssAnon:")
    }
    return (vals.get("VmRSS:", 0.0), vals.get("RssAnon:", 0.0))


def read_soc_temp_c() -> float | None:
    try:
        raw = Path("/sys/class/thermal/thermal_zone0/temp").read_text(encoding="utf-8").strip()
        return int(raw) / 1000.0
    except (OSError, ValueError):
        return None
