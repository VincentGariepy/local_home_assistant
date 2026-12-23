from __future__ import annotations

import asyncio
import contextlib
import json
import sys
from pathlib import Path

from tools.registry import ToolParam, ToolSchema, ToolSpec, require_str

MAX_EXPRESSION_LENGTH = 500
_WORKER_PATH = Path(__file__).resolve().with_name("_calc_worker.py")

CALCULATE_TOOL_SCHEMA = ToolSchema(
    name="calculate",
    description=(
        "Evaluate safe math, stats, dates, and unit conversions. "
        "Helpers: today(), weekday(iso?), days_until(iso), date_diff(a, b), add_days(n, iso?), "
        "mean/median/stdev, randint/choice, convert(val, from_u, to_u), "
        "math.*/random.*/statistics.*. "
        "Examples: '15 * 0.84', \"weekday('2026-12-25')\", "
        "\"days_until('2026-12-25')\", \"convert(72, 'F', 'C')\"."
    ),
    params=(ToolParam(name="expression", schema_type="string", required=True),),
)


_INVALID_JSON = object()


def format_result(value: object) -> str:
    if isinstance(value, float):
        return f"{(0.0 if value == 0.0 else value):.12g}"
    if isinstance(value, (list, tuple)):
        return ", ".join(format_result(item) for item in value)
    return str(value)


async def _kill_and_reap(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            proc.kill()
        await proc.communicate()


async def evaluate_expression(
    expression: str,
    *,
    timeout_s: float = 2.5,
    today_iso: str | None = None,
) -> str:
    expr = expression.strip()
    if not expr or len(expr) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression must be 1..{MAX_EXPRESSION_LENGTH} characters.")
    payload = json.dumps({"expression": expr, "today": today_iso}).encode("utf-8")
    # Isolated subprocess (-I -S, empty env, no fork) enforces RLIMIT_AS/RLIMIT_CPU safely
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-S",
        str(_WORKER_PATH),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        env={},
    )
    try:
        stdout_bytes, _ = await asyncio.wait_for(proc.communicate(payload), timeout=timeout_s)
    except TimeoutError as exc:
        await _kill_and_reap(proc)
        raise ValueError("Calculation timed out.") from exc
    except BaseException:
        await _kill_and_reap(proc)
        raise

    raw_out = stdout_bytes.decode("utf-8", errors="replace").strip()
    try:
        data: object = json.loads(raw_out) if raw_out else None
    except ValueError:
        data = _INVALID_JSON
    if proc.returncode != 0:
        if isinstance(data, dict) and isinstance(data.get("error"), str):
            raise ValueError(data["error"])
        raise ValueError(f"Calculation worker failed (exit {proc.returncode}).")
    if data is _INVALID_JSON:
        raise ValueError("Calculation worker returned invalid output.")
    if not isinstance(data, dict) or not isinstance(data.get("ok"), bool):
        raise ValueError("Calculation worker returned malformed response.")
    if not data["ok"]:
        raise ValueError(str(data.get("error") or "Calculation failed."))
    return format_result(data.get("value"))


async def _handle_calculate(args: dict[str, object]) -> str:
    return await evaluate_expression(require_str(args, "expression"))


def calculate_tool_spec() -> ToolSpec:
    return CALCULATE_TOOL_SCHEMA.bind(_handle_calculate)
