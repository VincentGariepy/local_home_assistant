from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from datetime import date
from pathlib import Path

import httpx

from core.config import AddressesSettingsConfig, PromptsConfig, Tone, load_addresses
from tools.calc_tool import CALCULATE_TOOL_SCHEMA
from tools.registry import JsonMap as JsonMap
from tools.registry import ToolParam, ToolSchema
from tools.timer_tool import TIMER_TOOL_SCHEMAS

DEFAULT_LOCATION_KEYS: tuple[str, ...] = (
    "home_address", "chantal_address", "olivia_address",
)

_WEB_TOOL_SCHEMAS: tuple[ToolSchema, ...] = (
    ToolSchema(
        name="get_weather",
        description="Fetch current, hourly, or daily weather forecast for a location.",
        params=(
            ToolParam("kind", "string", default="current", enum=("current", "hourly", "daily")),
            ToolParam("location", "string", default="home_address"),
            ToolParam("days", "integer", default=3),
        ),
    ),
    ToolSchema(
        name="get_route",
        description="Estimate driving time and distance with live traffic.",
        params=(
            ToolParam("destination", "string", required=True),
            ToolParam("origin", "string", default="home_address"),
        ),
    ),
    ToolSchema(
        name="web_search",
        description="Search the live web for recent facts, sports, or news.",
        params=(ToolParam("query", "string", required=True),),
    ),
)

TOOLS: tuple[JsonMap, ...] = tuple(
    schema.to_openai_schema()
    for schema in (*TIMER_TOOL_SCHEMAS, *_WEB_TOOL_SCHEMAS, CALCULATE_TOOL_SCHEMA)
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


def as_float(value: object) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def clip_preview(text: str, limit: int = 58) -> str:
    return text.replace("\n", " ").strip()[:limit]


def saved_location_keys(
    settings: AddressesSettingsConfig, environ: Mapping[str, str] | None = None
) -> tuple[str, ...]:
    locations = load_addresses(settings, environ=environ).locations
    keys = set(DEFAULT_LOCATION_KEYS) | set(locations)
    return tuple(sorted(keys, key=lambda key: (key != "home_address", key)))


def build_system_prompt(
    prompts: PromptsConfig,
    tone: Tone,
    location_keys: tuple[str, ...] = (),
) -> str:
    # Date-only (never HH:MM) keeps llama-server's KV prefix cache warm across turns
    parts = [prompts.system_prompt(tone), f"Today's date is {date.today().isoformat()}."]
    if location_keys:
        keys = ", ".join(location_keys)
        parts.append(
            "Saved location keys (use these exact keys for home or known people, "
            f"default to home_address): {keys}."
        )
    return "\n".join(parts)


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


def iter_sse_json(response: httpx.Response, *, stop_token: str | None = None) -> Iterator[JsonMap]:
    for line in response.iter_lines():
        if not line.startswith("data:"):
            continue
        body = line[5:].strip()
        if not body:
            continue
        if stop_token is not None and body == stop_token:
            break
        yield as_map(json.loads(body))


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
