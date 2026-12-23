from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from datetime import date
from pathlib import Path

import httpx

from core.config import AddressesSettingsConfig, PromptsConfig, Tone, load_addresses

JsonMap = dict[str, object]
DEFAULT_LOCATION_KEYS: tuple[str, ...] = (
    "home_address", "chantal_address", "olivia_address",
)


def _tool_schema(
    name: str, description: str, properties: JsonMap, required: tuple[str, ...] = ()
) -> JsonMap:
    parameters: JsonMap = {
        "type": "object", "properties": properties, "additionalProperties": False,
    }
    if required:
        parameters["required"] = list(required)
    function_def: JsonMap = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": function_def}


TOOLS: tuple[JsonMap, ...] = (
    _tool_schema(
        name="add_timer",
        description="Start a named local countdown timer.",
        properties={
            "name": {"type": "string"},
            "seconds": {"type": "integer", "default": 0},
            "minutes": {"type": "integer", "default": 0},
            "hours": {"type": "integer", "default": 0},
        },
        required=("name",),
    ),
    _tool_schema(
        name="list_timers", description="List active timers and remaining time.", properties={}
    ),
    _tool_schema(
        name="delete_timer", description="Cancel an active timer by name.",
        properties={"name": {"type": "string"}}, required=("name",),
    ),
    _tool_schema(
        name="get_weather",
        description="Fetch current, hourly, or daily weather forecast for a location.",
        properties={
            "kind": {
                "type": "string", "enum": ["current", "hourly", "daily"], "default": "current",
            },
            "location": {"type": "string", "default": "home_address"},
            "days": {"type": "integer", "default": 3},
        },
    ),
    _tool_schema(
        name="get_route",
        description="Estimate driving time and distance with live traffic.",
        properties={
            "destination": {"type": "string"},
            "origin": {"type": "string", "default": "home_address"},
        },
        required=("destination",),
    ),
    _tool_schema(
        name="web_search", description="Search the live web for recent facts, sports, or news.",
        properties={"query": {"type": "string"}}, required=("query",),
    ),
    _tool_schema(
        name="calculate",
        description=(
            "Evaluate safe math, dates, or unit conversions. Examples: "
            "'15 * 0.84', \"days_until('2026-12-25')\", \"convert(72, 'F', 'C')\"."
        ),
        properties={"expression": {"type": "string"}},
        required=("expression",),
    ),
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
