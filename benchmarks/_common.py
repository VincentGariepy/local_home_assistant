from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date

import httpx

from core.config import PromptsConfig, Tone

JsonMap = dict[str, object]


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
        description="Fetch current weather or multi-day forecast for a location.",
        properties={
            "kind": {"type": "string", "enum": ["current", "forecast"], "default": "current"},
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


def build_system_prompt(prompts: PromptsConfig, tone: Tone, suffix: str = "") -> str:
    # Date-only (never HH:MM) keeps llama-server's KV prefix cache warm across turns
    text = f"{prompts.system_prompt(tone)}\nToday's date is {date.today().isoformat()}."
    return f"{text}\n{suffix}" if suffix else text


def tool_default_args(tool_name: str) -> JsonMap:
    for tool in TOOLS:
        fn = as_map(tool.get("function"))
        if fn.get("name") == tool_name:
            props = as_map(as_map(fn.get("parameters")).get("properties"))
            return {
                key: prop["default"]
                for key, raw_prop in props.items()
                if "default" in (prop := as_map(raw_prop))
            }
    return {}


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
