from __future__ import annotations

import asyncio
import math

import pytest

from tools.calc_tool import (
    CALCULATE_TOOL_SCHEMA,
    calculate_tool_spec,
    evaluate_expression,
    format_result,
)
from tools.registry import ToolRegistry


def test_format_result() -> None:
    assert format_result(-0.0) == "0"
    assert format_result(0.0) == "0"
    assert format_result(0.1 + 0.2) == "0.3"
    assert format_result(13.212000000000002) == "13.212"
    assert format_result(10_000_000_000.0) == "10000000000"
    assert format_result([1, 2.5, True]) == "1, 2.5, True"
    assert format_result(("a", 3)) == "a, 3"
    assert format_result(False) == "False"
    assert format_result("Friday") == "Friday"


async def test_calc_math_stats_random_and_control_flow() -> None:
    cases = (
        ("15 * 0.84", "12.6"),
        ("0.1 + 0.2", "0.3"),
        ("2 ** -3", "0.125"),
        ("sqrt(144) + math.ceil(2.1)", "15"),
        ("math.hypot(3, 4)", "5"),
        ("round(math.sin(math.radians(30)), 2)", "0.5"),
        ("mean([10, 20, 30])", "20"),
        ("median([1, 9, 3])", "3"),
        ("round(stdev([2, 4, 4, 4, 5, 5, 7, 9]), 2)", "2.14"),
        ("statistics.mode([1, 2, 2])", "2"),
        ("randint(7, 7)", "7"),
        ("choice(['only'])", "only"),
        ("random.randint(4, 4)", "4"),
        ("1 < 2 < 3", "True"),
        ("1 < 3 < 2", "False"),
        ("not False", "True"),
        ("not (2 > 1)", "False"),
        ("False and (1 / 0)", "False"),
        ("True or (1 / 0)", "True"),
        ("10 if 2 < 3 else 5", "10"),
        ("10 if 2 > 3 else 5", "5"),
    )
    for expr, expected in cases:
        assert await evaluate_expression(expr) == expected


async def test_calc_dates() -> None:
    cases = (
        ("today()", "2026-06-15"),
        ("weekday()", "Monday"),
        ("weekday('2026-12-25')", "Friday"),
        ("days_until('2026-06-25')", "10"),
        ("date_diff('2026-06-01', '2026-06-15')", "14"),
        ("add_days(10)", "2026-06-25"),
        ("add_days(-5, '2026-06-15')", "2026-06-10"),
    )
    for expr, expected in cases:
        assert await evaluate_expression(expr, today_iso="2026-06-15") == expected

    bad_date_exprs = (
        "weekday('2026-02-30')",
        "days_until('2026-02-30')",
        "add_days(400000)",
        "add_days(True)",
    )
    for bad in bad_date_exprs:
        with pytest.raises(ValueError):
            await evaluate_expression(bad, today_iso="2026-06-15")


async def test_calc_unit_conversions() -> None:
    exact_cases = (
        ("convert(0, 'celsius', 'fahrenheit')", "32"),
        ("convert(0, 'K', 'C')", "-273.15"),
        ("convert(-273.15, 'deg c', 'K')", "0"),
        ("convert(212, 'degrees fahrenheit', 'degrees celsius')", "100"),
        ("convert(2, 'GB', 'MB')", "2048"),
        ("convert(1500, 'ms', 's')", "1.5"),
        ("convert(90, 'min', 'h')", "1.5"),
        ("convert(1, 'bar', 'kpa')", "100"),
        ("convert(36, 'km/hr', 'mps')", "10"),
    )
    for expr, expected in exact_cases:
        assert await evaluate_expression(expr) == expected

    approx_cases = (
        ("convert(72, 'F', 'C')", 22.22222222),
        ("convert(10, 'km', 'miles')", 6.213712),
        ("convert(1, 'kg', 'lbs')", 2.204623),
        ("convert(2, 'cups', 'ml')", 473.1765),
        ("convert(100, 'km/h', 'miles per hour')", 62.137119),
        ("convert(10, 'm/s', 'mph')", 22.369363),
        ("convert(100, 'sqft', 'sqm')", 9.290304),
        ("convert(32, 'psi', 'kpa')", 220.632233),
        ("convert(1, 'bar', 'psi')", 14.503774),
    )
    for expr, expected_num in approx_cases:
        assert math.isclose(float(await evaluate_expression(expr)), expected_num, rel_tol=1e-5)

    for bad in (
        "convert(-1, 'K', 'C')",
        "convert(-300, 'C', 'F')",
        "convert(1, 'kg', 'km')",
        "convert(1, 'ms', 'mph')",
        "convert(1, 'furlong', 'm')",
    ):
        with pytest.raises(ValueError):
            await evaluate_expression(bad)


async def test_calc_security_and_dos_limits() -> None:
    deep_expr = "abs(" * 13 + "1" + ")" * 13
    with pytest.raises(ValueError, match="nesting depth"):
        await evaluate_expression(deep_expr)

    wide_list_expr = "[" + ",".join(["1"] * 85) + "]"
    assert len(wide_list_expr) <= 500
    with pytest.raises(ValueError, match="too complex"):
        await evaluate_expression(wide_list_expr)

    big_int_expr = "(10**1000)*(10**1000)*(10**1000)*(10**1000)*(10**1000)"
    with pytest.raises(ValueError, match="too large"):
        await evaluate_expression(big_int_expr)

    blocked_expressions = (
        "__import__('os')",
        "().__class__.__bases__",
        "True or __import__('os')",
        "1+" * 260,
        "+".join(["1"] * 45),
        "9**9**9",
        "pow(10, 5000)",
        "(-1)**0.5",
        "0**-1",
        "'a' * 1000000",
        "[1] * 1000000",
        "[1e308 * 10]",
        "min(*[1, 2])",
        "[1, 2][0]",
        "[x for x in [1, 2]]",
        "1 << 100",
        "today",
        "sqrt",
        "pi()",
        "1 + * 2",
        "1 / 0",
        "",
    )
    for blocked in blocked_expressions:
        with pytest.raises(ValueError):
            await evaluate_expression(blocked)


async def test_calc_timeout_and_cancellation_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="Calculation timed out"):
        await evaluate_expression("1 + 1", timeout_s=0.001)

    spawned: list[asyncio.subprocess.Process] = []
    started = asyncio.Event()
    real_spawn = asyncio.create_subprocess_exec

    async def capture_spawn(
        *args: str,
        stdin: int | None = None,
        stdout: int | None = None,
        stderr: int | None = None,
        env: dict[str, str] | None = None,
    ) -> asyncio.subprocess.Process:
        proc = await real_spawn(*args, stdin=stdin, stdout=stdout, stderr=stderr, env=env)
        spawned.append(proc)
        started.set()
        return proc

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture_spawn)

    task = asyncio.create_task(evaluate_expression("1 + 1", timeout_s=5.0))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(spawned) == 1
    assert spawned[0].returncode is not None


async def test_calc_tool_via_registry() -> None:
    for hint in ("weekday", "days_until", "convert"):
        assert hint in CALCULATE_TOOL_SCHEMA.description

    reg = ToolRegistry([calculate_tool_spec()])
    ok_res = await reg.execute("calculate", '{"expression": "73.40 * 0.18"}')
    assert (ok_res.ok, ok_res.mutating, ok_res.output) == (True, False, "13.212")

    bad_res = await reg.execute("calculate", '{"expression": "__import__(\'os\')"}')
    assert (bad_res.ok, bad_res.mutating) == (False, False)
    assert bad_res.output.startswith("Error:")
