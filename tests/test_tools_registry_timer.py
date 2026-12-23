from __future__ import annotations

import pytest

from tools.registry import (
    AttemptTracker,
    ToolParam,
    ToolRegistry,
    ToolSchema,
    require_int,
    require_str,
)
from tools.timer_tool import MAX_TIMER_SECONDS, TimerManager, format_duration


async def _noop(_args: dict[str, object]) -> str:
    return "ok"


def _as_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return value


def _demo_schema() -> ToolSchema:
    return ToolSchema(
        name="demo",
        description="Demo tool.",
        params=(
            ToolParam("name", "string", required=True),
            ToolParam("count", "integer", default=2),
            ToolParam("ratio", "number", default=0.5),
            ToolParam("flag", "boolean", default=False),
            ToolParam("mode", "string", default="fast", enum=("fast", "slow")),
        ),
    )


def test_tool_param_and_schema_invariants() -> None:
    invalid_builders = (
        lambda: ToolParam(" ", "string"),
        lambda: ToolParam("x", "string", required=True, default="a"),
        lambda: ToolParam("n", "integer", default=True),
        lambda: ToolParam("n", "integer", enum=("1", "2")),
        lambda: ToolParam("k", "string", enum=("a", "b"), default="c"),
        lambda: ToolParam("r", "number", default=float("nan")),
        lambda: ToolSchema(" ", "desc"),
        lambda: ToolSchema("valid", "   "),
        lambda: ToolSchema("dup", "d", (ToolParam("a", "string"), ToolParam("a", "integer"))),
        lambda: ToolRegistry(max_output_tokens=0),
        lambda: ToolRegistry(max_output_tokens=-5),
        lambda: ToolRegistry(max_retries=0),
    )
    for build in invalid_builders:
        with pytest.raises(ValueError):
            build()

    spec = ToolSchema(name="one", description="desc").bind(_noop)
    with pytest.raises(ValueError):
        ToolRegistry([spec]).register(spec)


def test_registry_schemas_openai_and_gemini() -> None:
    demo = _demo_schema().bind(_noop)
    reg = ToolRegistry([*TimerManager().tool_specs(), demo])

    assert reg.has("demo")
    assert not reg.has("unknown")
    assert reg.get("demo") is demo
    assert reg.names() == frozenset({"add_timer", "list_timers", "delete_timer", "demo"})

    openai = {
        str(_as_dict(tool["function"])["name"]): _as_dict(tool["function"])
        for tool in reg.openai_schemas()
    }
    add_params = _as_dict(openai["add_timer"]["parameters"])
    assert add_params["additionalProperties"] is False
    assert add_params["required"] == ["name"]
    assert _as_dict(_as_dict(add_params["properties"])["minutes"])["default"] == 0
    assert "required" not in _as_dict(openai["list_timers"]["parameters"])

    gemini_decls = reg.gemini_declarations()
    assert isinstance(gemini_decls, tuple)
    gemini = {str(decl["name"]): decl for decl in gemini_decls}
    assert "parameters" not in gemini["list_timers"]
    demo_params = _as_dict(gemini["demo"]["parameters"])
    assert "additionalProperties" not in demo_params
    mode_prop = _as_dict(_as_dict(demo_params["properties"])["mode"])
    assert "default" not in mode_prop
    assert mode_prop["enum"] == ["fast", "slow"]


def test_registry_validate_and_merge_args() -> None:
    optional_only = ToolSchema(
        name="opt",
        description="Optional only.",
        params=(ToolParam("limit", "integer", default=5),),
    ).bind(_noop)
    reg = ToolRegistry([_demo_schema().bind(_noop), optional_only])

    assert reg.validate_and_merge_args("opt", "") == {"limit": 5}
    assert reg.validate_and_merge_args("demo", '{"name": "a", "count": null}') == {
        "name": "a",
        "count": 2,
        "ratio": 0.5,
        "flag": False,
        "mode": "fast",
    }
    assert reg.validate_and_merge_args("demo", {"name": "a", "ratio": 3})["ratio"] == 3

    coerced_from_json = reg.validate_and_merge_args("demo", '{"name": "a", "count": 10.0}')
    assert coerced_from_json["count"] == 10
    assert type(coerced_from_json["count"]) is int

    coerced_from_dict = reg.validate_and_merge_args("demo", {"name": "a", "count": -0.0})
    assert coerced_from_dict["count"] == 0
    assert type(coerced_from_dict["count"]) is int

    for bad_num in (
        {"name": "a", "ratio": float("inf")},
        {"name": "a", "ratio": float("nan")},
        {"name": "a", "ratio": 10**400},
        f'{{"name": "a", "ratio": {10**400}}}',
    ):
        with pytest.raises(ValueError, match="finite number"):
            reg.validate_and_merge_args("demo", bad_num)

    bad_payloads: tuple[str | dict[str, object], ...] = (
        "{broken",
        "[1, 2]",
        "{}",
        '{"name": null}',
        '{"name": "a", "extra": 1}',
        '{"name": "a", "count": true}',
        '{"name": "a", "count": 1.5}',
        {"name": "a", "count": float("inf")},
        {"name": "a", "count": float("nan")},
        '{"name": "a", "ratio": false}',
        '{"name": "a", "ratio": "0.5"}',
        '{"name": "a", "flag": 1}',
        '{"name": "a", "mode": "invalid"}',
        '{"name": "a", "count": ' + ("9" * 5000) + "}",
    )
    for bad in bad_payloads:
        with pytest.raises(ValueError):
            reg.validate_and_merge_args("demo", bad)

    assert require_str({"k": "v"}, "k") == "v"
    assert require_str({}, "k", default="fallback") == "fallback"
    assert require_int({}, "n", default=7) == 7
    with pytest.raises(ValueError):
        require_str({}, "k")
    with pytest.raises(ValueError):
        require_int({"n": True}, "n")


async def test_registry_execute_retries_and_canonicalization() -> None:
    calls = 0

    async def handler(args: dict[str, object]) -> str:
        nonlocal calls
        calls += 1
        if args["a"] == "fail":
            raise ValueError("bad input")
        return f"{args['a']}:{args['b']}"

    spec = ToolSchema(
        name="act",
        description="Act.",
        params=(
            ToolParam("a", "string", required=True),
            ToolParam("b", "integer", default=1),
        ),
    ).bind(handler)
    reg = ToolRegistry([spec], max_retries=2)
    attempts = AttemptTracker()

    # Reordered keys and omitted-vs-explicit defaults must share one retry bucket
    r1 = await reg.execute("act", '{"a": "fail"}', attempts=attempts)
    r2 = await reg.execute("act", '{"b": 1, "a": "fail"}', attempts=attempts)
    r3 = await reg.execute("act", '{"a": "fail", "b": 1.0}', attempts=attempts)
    assert [r.ok for r in (r1, r2, r3)] == [False, False, False]
    assert "maximum retries" in r3.output.lower()
    assert calls == 2

    # Distinct arguments remain unaffected
    distinct = await reg.execute("act", '{"a": "ok", "b": 2}', attempts=attempts)
    assert (distinct.ok, distinct.output) == (True, "ok:2")

    # Unknown tool calls are also retry-capped
    missing = [await reg.execute("missing", "{}", attempts=attempts) for _ in range(3)]
    assert [(r.ok, r.mutating) for r in missing] == [(False, False)] * 3
    assert "maximum retries" in missing[2].output.lower()


async def test_registry_execute_truncation_mutating_and_errors() -> None:
    async def handler(args: dict[str, object]) -> str:
        mode = require_str(args, "mode")
        if mode == "fail":
            raise ValueError("bad mode")
        if mode == "bug":
            raise RuntimeError("internal bug")
        return "x" * 200 if mode == "long" else "ok"

    spec = ToolSchema(
        name="act",
        description="Act.",
        params=(ToolParam("mode", "string", default="ok"),),
        mutating=True,
    ).bind(handler)
    reg = ToolRegistry([spec], max_output_tokens=20)
    assert (reg.is_mutating("act"), reg.is_mutating("missing")) == (True, False)

    long_res = await reg.execute("act", '{"mode": "long"}')
    assert (long_res.ok, long_res.mutating) == (True, True)
    assert len(long_res.output) <= 60
    assert long_res.output.endswith("... [truncated]")

    tiny_reg = ToolRegistry([spec], max_output_tokens=3)
    tiny_res = await tiny_reg.execute("act", '{"mode": "long"}')
    assert tiny_res.ok is True
    assert len(tiny_res.output) <= 9

    fail_res = await reg.execute("act", '{"mode": "fail"}')
    assert (fail_res.ok, fail_res.mutating) == (False, False)

    bad_arg_res = await reg.execute("act", '{"mode": 123}')
    assert (bad_arg_res.ok, bad_arg_res.mutating) == (False, False)

    with pytest.raises(RuntimeError, match="internal bug"):
        await reg.execute("act", '{"mode": "bug"}')


def test_format_duration() -> None:
    cases = (
        (0, "0 seconds"),
        (1, "1 second"),
        (45, "45 seconds"),
        (600, "10 minutes"),
        (5400, "1 hour and 30 minutes"),
        (3725, "1 hour, 2 minutes, and 5 seconds"),
        (86400, "1 day"),
        (172800, "2 days"),
        (90061, "1 day, 1 hour, 1 minute, and 1 second"),
    )
    for seconds, expected in cases:
        assert format_duration(seconds) == expected
    with pytest.raises(ValueError):
        format_duration(-1)


def test_timer_manager_add_and_disambiguation() -> None:
    now = [100.0]
    mgr = TimerManager(clock=lambda: now[0])

    assert mgr.add("  pasta  water  ", minutes=2).name == "pasta water"
    assert mgr.add("Pasta", seconds=30).name == "Pasta"
    assert mgr.add("pasta", minutes=5).name == "pasta #2"
    assert mgr.add("PASTA", minutes=10).name == "PASTA #3"

    # Expired "Pasta" must not block reusing "pasta", while remaining in pop_expired()
    now[0] = 135.0
    assert mgr.add("pasta", minutes=4).name == "pasta"
    assert [entry.name for entry in mgr.pop_expired()] == ["Pasta"]

    invalid_adds = (
        ("  ", 10, 0),
        ("zero", 0, 0),
        ("neg", 120, -1),
        ("huge", MAX_TIMER_SECONDS + 1, 0),
    )
    for name, secs, mins in invalid_adds:
        with pytest.raises(ValueError):
            mgr.add(name, seconds=secs, minutes=mins)


def test_timer_manager_list_expiry_and_pop() -> None:
    now = [100.0]
    mgr = TimerManager(clock=lambda: now[0])

    # Out-of-order durations must be listed sorted by ends_at
    mgr.add("long", minutes=10)
    mgr.add("short", seconds=30)
    mgr.add("medium", minutes=5)
    assert [(entry.name, rem) for entry, rem in mgr.list_active()] == [
        ("short", 30),
        ("medium", 300),
        ("long", 600),
    ]

    now[0] = 129.2
    assert mgr.list_active()[0][1] == 1

    now[0] = 135.0
    assert [entry.name for entry, _ in mgr.list_active()] == ["medium", "long"]
    assert [entry.name for entry in mgr.pop_expired()] == ["short"]
    assert mgr.pop_expired() == []


def test_timer_manager_delete_matching() -> None:
    now = [0.0]
    mgr = TimerManager(clock=lambda: now[0])
    mgr.add("Pasta", minutes=10)
    mgr.add("pasta", minutes=5)
    mgr.add("Oven timer", minutes=20)

    deleted_oven = mgr.delete("oven")
    assert deleted_oven is not None and deleted_oven.name == "Oven timer"

    deleted_exact = mgr.delete("pasta timer")
    assert deleted_exact is not None and deleted_exact.name == "Pasta"

    deleted_sole_numbered = mgr.delete("pasta timer")
    assert deleted_sole_numbered is not None and deleted_sole_numbered.name == "pasta #2"

    assert mgr.delete("nonexistent") is None
    assert mgr.delete("   ") is None

    for mins in (5, 6, 7):
        mgr.add("tea", minutes=mins)
    first_tea = mgr.delete("tea")
    assert first_tea is not None and first_tea.name == "tea"
    # Ambiguous between "tea #2" and "tea #3": refuse to guess
    assert mgr.delete("tea") is None
    assert [entry.name for entry, _ in mgr.list_active()] == ["tea #2", "tea #3"]


async def test_timer_tools_via_registry() -> None:
    now = [0.0]
    reg = ToolRegistry(TimerManager(clock=lambda: now[0]).tool_specs())

    r_empty = await reg.execute("delete_timer", '{"name": "pasta"}')
    assert (r_empty.ok, r_empty.mutating) == (False, False)
    assert "No active timers." in r_empty.output

    r_add = await reg.execute("add_timer", '{"name": "pasta", "minutes": 10}')
    assert (r_add.ok, r_add.mutating) == (True, True)
    assert r_add.output == "Started timer 'pasta' for 10 minutes."

    now[0] = 18.0
    r_list = await reg.execute("list_timers", "")
    assert (r_list.ok, r_list.mutating) == (True, False)
    assert r_list.output == "Active timers: pasta (9 minutes and 42 seconds left)."

    r_miss = await reg.execute("delete_timer", '{"name": "eggs"}')
    assert (r_miss.ok, r_miss.mutating) == (False, False)
    assert "No active timer named 'eggs'" in r_miss.output
    assert "Active timers: pasta" in r_miss.output

    r_del = await reg.execute("delete_timer", '{"name": "pasta timer"}')
    assert (r_del.ok, r_del.mutating, r_del.output) == (True, True, "Deleted timer 'pasta'.")
    assert (await reg.execute("list_timers", "")).output == "No active timers."

    for mins in (5, 6, 7):
        assert (await reg.execute("add_timer", f'{{"name": "tea", "minutes": {mins}}}')).ok
    assert (await reg.execute("delete_timer", '{"name": "tea"}')).ok

    r_ambig = await reg.execute("delete_timer", '{"name": "tea"}')
    assert (r_ambig.ok, r_ambig.mutating) == (False, False)
    assert "Multiple active timers match 'tea': tea #2, tea #3." in r_ambig.output
