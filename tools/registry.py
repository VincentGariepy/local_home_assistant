from __future__ import annotations

import json
import math
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

type JsonMap = dict[str, object]
type ToolHandler = Callable[[dict[str, object]], Awaitable[str]]
type ParamType = Literal["string", "integer", "number", "boolean"]
type ParamScalar = str | int | float | bool

_CHARS_PER_TOKEN = 3
_TRUNCATE_SUFFIX = "... [truncated]"
_RETRY_LIMIT_MSG = (
    "Error: maximum retries reached for this call; "
    "try different arguments or answer without retrying."
)


def require_str(args: Mapping[str, object], key: str, *, default: str | None = None) -> str:
    val = args.get(key)
    if val is None and default is not None:
        return default
    if not isinstance(val, str):
        raise ValueError(f"Argument '{key}' must be a string.")
    return val


def require_int(args: Mapping[str, object], key: str, *, default: int | None = None) -> int:
    val = args.get(key)
    if val is None and default is not None:
        return default
    if not isinstance(val, int) or isinstance(val, bool):
        raise ValueError(f"Argument '{key}' must be an integer.")
    return val


def _matches_type(value: object, schema_type: ParamType) -> bool:
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "boolean":
        return isinstance(value, bool)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if schema_type == "integer":
        return isinstance(value, int)
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def _canonical_args(raw_args: str | Mapping[str, object]) -> str:
    try:
        obj: object = _parse_args_mapping(raw_args) if isinstance(raw_args, str) else dict(raw_args)
        return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    except ValueError:
        return raw_args.strip() if isinstance(raw_args, str) else repr(sorted(raw_args.items()))


def _parse_args_mapping(raw_args: str | Mapping[str, object]) -> Mapping[str, object]:
    if not isinstance(raw_args, str):
        return raw_args
    stripped = raw_args.strip()
    if not stripped:
        return {}
    try:
        parsed: object = json.loads(stripped)
    except ValueError as exc:
        raise ValueError(f"Invalid JSON arguments: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("Tool arguments must be a JSON object.")
    return parsed


class AttemptTracker:
    def __init__(self) -> None:
        self._counts: dict[tuple[str, str], int] = {}

    def consume(self, tool_name: str, canonical_args: str, *, max_retries: int) -> bool:
        key = (tool_name, canonical_args)
        count = self._counts.get(key, 0)
        if count >= max_retries:
            return False
        self._counts[key] = count + 1
        return True


@dataclass(frozen=True, slots=True)
class ToolParam:
    name: str
    schema_type: ParamType
    required: bool = False
    default: ParamScalar | None = None
    enum: tuple[str, ...] = ()
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("ToolParam.name must be non-empty")
        if self.required and self.default is not None:
            raise ValueError(f"ToolParam '{self.name}' cannot be both required and have a default")
        if self.enum and self.schema_type != "string":
            raise ValueError(f"ToolParam '{self.name}' enum requires schema_type='string'")
        if self.default is not None:
            if not _matches_type(self.default, self.schema_type):
                raise ValueError(f"ToolParam '{self.name}' default does not match schema_type")
            if self.enum and self.default not in self.enum:
                raise ValueError(f"ToolParam '{self.name}' default {self.default!r} not in enum")

    def to_property_schema(self, *, include_default: bool) -> JsonMap:
        prop: JsonMap = {"type": self.schema_type}
        if self.description:
            prop["description"] = self.description
        if self.enum:
            prop["enum"] = list(self.enum)
        if include_default and self.default is not None:
            prop["default"] = self.default
        return prop


@dataclass(frozen=True, slots=True)
class ToolSchema:
    name: str
    description: str
    params: tuple[ToolParam, ...] = ()
    mutating: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.description.strip():
            raise ValueError("ToolSchema name and description must be non-empty")
        if len({p.name for p in self.params}) != len(self.params):
            raise ValueError(f"ToolSchema '{self.name}' contains duplicate parameter names")

    def _parameters_schema(self, *, include_default: bool, forbid_extra: bool) -> JsonMap:
        props: JsonMap = {
            p.name: p.to_property_schema(include_default=include_default) for p in self.params
        }
        schema: JsonMap = {"type": "object", "properties": props}
        if forbid_extra:
            schema["additionalProperties"] = False
        if required := [p.name for p in self.params if p.required]:
            schema["required"] = required
        return schema

    def to_openai_schema(self) -> JsonMap:
        params = self._parameters_schema(include_default=True, forbid_extra=True)
        fn: JsonMap = {"name": self.name, "description": self.description, "parameters": params}
        return {"type": "function", "function": fn}

    def to_gemini_declaration(self) -> JsonMap:
        decl: JsonMap = {"name": self.name, "description": self.description}
        # Gemini v1beta rejects OBJECT parameters with empty properties and unsupported keys
        if self.params:
            decl["parameters"] = self._parameters_schema(include_default=False, forbid_extra=False)
        return decl

    def bind(self, handler: ToolHandler) -> ToolSpec:
        return ToolSpec(schema=self, handler=handler)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    schema: ToolSchema
    handler: ToolHandler

    @property
    def name(self) -> str:
        return self.schema.name

    @property
    def description(self) -> str:
        return self.schema.description

    @property
    def params(self) -> tuple[ToolParam, ...]:
        return self.schema.params

    @property
    def mutating(self) -> bool:
        return self.schema.mutating

    def to_openai_schema(self) -> JsonMap:
        return self.schema.to_openai_schema()

    def to_gemini_declaration(self) -> JsonMap:
        return self.schema.to_gemini_declaration()


@dataclass(frozen=True, slots=True)
class ToolResult:
    name: str
    ok: bool
    output: str
    duration_ms: float
    mutating: bool


class ToolRegistry:
    def __init__(
        self,
        tools: Sequence[ToolSpec] = (),
        *,
        max_output_tokens: int = 250,
        max_retries: int = 2,
    ) -> None:
        if max_output_tokens <= 0 or max_retries <= 0:
            raise ValueError("max_output_tokens and max_retries must be > 0")
        self._tools: dict[str, ToolSpec] = {}
        self._max_output_chars = max_output_tokens * _CHARS_PER_TOKEN
        self._max_retries = max_retries
        for spec in tools:
            self.register(spec)

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool name: '{spec.name}'")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        return self._tools[name]

    def has(self, name: str) -> bool:
        return name in self._tools

    def is_mutating(self, name: str) -> bool:
        spec = self._tools.get(name)
        return spec is not None and spec.mutating

    def names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def openai_schemas(self) -> tuple[JsonMap, ...]:
        return tuple(spec.to_openai_schema() for spec in self._tools.values())

    def gemini_declarations(self) -> tuple[JsonMap, ...]:
        return tuple(spec.to_gemini_declaration() for spec in self._tools.values())

    def validate_and_merge_args(
        self, tool_name: str, raw_args: str | Mapping[str, object]
    ) -> dict[str, object]:
        spec = self._tools.get(tool_name)
        if spec is None:
            raise ValueError(f"Unknown tool '{tool_name}'.")
        args_map = _parse_args_mapping(raw_args)
        allowed = {p.name for p in spec.params}
        extra = sorted(k for k in args_map if k not in allowed)
        if extra:
            raise ValueError(f"Unknown argument(s) for '{tool_name}': {', '.join(extra)}.")
        merged: dict[str, object] = {}
        for p in spec.params:
            val = args_map.get(p.name)
            if val is None:
                if p.default is not None:
                    merged[p.name] = p.default
                elif p.required:
                    raise ValueError(f"Missing required argument '{p.name}' for '{tool_name}'.")
                continue
            # Gemini protobuf.Struct deserializes integer arguments as whole-number floats
            if (
                p.schema_type == "integer"
                and isinstance(val, float)
                and math.isfinite(val)
                and val.is_integer()
            ):
                val = int(val)
            if not _matches_type(val, p.schema_type):
                expected = "finite number" if p.schema_type == "number" else p.schema_type
                got = type(val).__name__
                raise ValueError(f"Argument '{p.name}' must be {expected}, got {got}.")
            if p.enum and val not in p.enum:
                raise ValueError(f"Argument '{p.name}' must be one of: {', '.join(p.enum)}.")
            merged[p.name] = val
        return merged

    async def execute(
        self,
        name: str,
        raw_args: str | Mapping[str, object],
        *,
        attempts: AttemptTracker | None = None,
    ) -> ToolResult:
        started = time.perf_counter()
        spec = self._tools.get(name)
        merged: dict[str, object] | None = None
        err_msg: str | None = None
        if spec is None:
            err_msg = f"Error: unknown tool '{name}'."
        else:
            # Validate before consuming attempts so canonical merged args share retry buckets
            try:
                merged = self.validate_and_merge_args(name, raw_args)
            except ValueError as exc:
                err_msg = f"Error: {exc}"
        canon = _canonical_args(merged if merged is not None else raw_args)
        if attempts is not None and not attempts.consume(
            name, canon, max_retries=self._max_retries
        ):
            return self._result(name, _RETRY_LIMIT_MSG, started, ok=False, mutating=False)
        if err_msg is not None:
            return self._result(name, err_msg, started, ok=False, mutating=False)
        assert spec is not None and merged is not None
        try:
            output = await spec.handler(merged)
        except ValueError as exc:
            return self._result(name, f"Error: {exc}", started, ok=False, mutating=False)
        return self._result(name, output, started, ok=True, mutating=spec.mutating)

    def _result(
        self,
        name: str,
        output: str,
        started: float,
        *,
        ok: bool,
        mutating: bool,
    ) -> ToolResult:
        lim = self._max_output_chars
        if len(output) > lim:
            cut = lim - len(_TRUNCATE_SUFFIX)
            output = output[:lim] if cut <= 0 else output[:cut].rstrip() + _TRUNCATE_SUFFIX
        return ToolResult(
            name=name,
            ok=ok,
            output=output,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            mutating=mutating,
        )
