from __future__ import annotations

import ast
import contextlib
import json
import math
import operator
import random
import resource
import statistics
import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

_MAX_EXPR_LEN = 500
_MAX_AST_NODES = 80
_MAX_AST_DEPTH = 12
_MAX_INT_BITS = 4096
_RLIMIT_AS_BYTES = 256 * 1024 * 1024  # 256 MB; 64 MB segfaults Python on aarch64
_RLIMIT_CPU_SECONDS = 2
_TEMP_UNITS = frozenset({"c", "f", "k"})

type CalcVal = int | float | str | bool | tuple[CalcVal, ...] | list[CalcVal]
type EnvEntry = CalcVal | Callable[..., CalcVal]

_UNIT_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "c": ("celsius", "centigrade", "degc", "deg c", "degrees c", "degrees celsius", "°c"),
    "f": ("fahrenheit", "degf", "deg f", "degrees f", "degrees fahrenheit", "°f"),
    "k": ("kelvin",),

    "mm": ("millimeter", "millimeters", "millimetre", "millimetres"),
    "cm": ("centimeter", "centimeters", "centimetre", "centimetres"),
    "m": ("meter", "meters", "metre", "metres"),
    "km": ("kilometer", "kilometers", "kilometre", "kilometres"),
    "in": ("inch", "inches"),
    "ft": ("foot", "feet"),
    "yd": ("yard", "yards"),
    "mi": ("mile", "miles"),

    "mg": ("milligram", "milligrams"),
    "g": ("gram", "grams"),
    "kg": ("kilogram", "kilograms"),
    "oz": ("ounce", "ounces"),
    "lb": ("lbs", "pound", "pounds"),

    "ml": ("milliliter", "milliliters", "millilitre", "millilitres"),
    "l": ("liter", "liters", "litre", "litres"),
    "tsp": ("teaspoon", "teaspoons"),
    "tbsp": ("tablespoon", "tablespoons"),
    "floz": ("fl oz", "fl_oz", "fluid ounce", "fluid ounces"),
    "cup": ("cups",),
    "pt": ("pint", "pints"),
    "qt": ("quart", "quarts"),
    "gal": ("gallon", "gallons"),

    "mps": ("m/s", "meters per second", "metres per second"),
    "kmh": ("km/h", "km/hr", "kph"),
    "mph": ("mi/h", "miles per hour"),

    "ms": ("millisecond", "milliseconds"),
    "s": ("sec", "secs", "second", "seconds"),
    "min": ("mins", "minute", "minutes"),
    "h": ("hr", "hrs", "hour", "hours"),
    "d": ("day", "days"),
    "wk": ("week", "weeks"),

    "sqin": ("sq in", "in2"),
    "sqft": ("sq ft", "ft2", "square foot", "square feet"),
    "sqm": ("sq m", "m2", "square meter", "square meters", "square metre", "square metres"),
    "acre": ("acres",),
    "ha": ("hectare", "hectares"),

    "psi": (),
    "kpa": (),
    "bar": (),

    "b": ("byte", "bytes"),
    "kb": ("kilobyte", "kilobytes"),
    "mb": ("megabyte", "megabytes"),
    "gb": ("gigabyte", "gigabytes"),
    "tb": ("terabyte", "terabytes"),
}

_UNIT_ALIASES: dict[str, str] = {
    alias: canon
    for canon, aliases in _UNIT_ALIAS_MAP.items()
    for alias in (canon, *aliases)
}

_LINEAR_GROUPS: tuple[tuple[str, dict[str, float]], ...] = (
    (
        "length",
        {
            "mm": 0.001,
            "cm": 0.01,
            "m": 1.0,
            "km": 1000.0,
            "in": 0.0254,
            "ft": 0.3048,
            "yd": 0.9144,
            "mi": 1609.344,
        },
    ),
    (
        "mass",
        {
            "mg": 0.001,
            "g": 1.0,
            "kg": 1000.0,
            "oz": 28.349523125,
            "lb": 453.59237,
        },
    ),
    (
        "volume",
        {
            "ml": 1.0,
            "l": 1000.0,
            "tsp": 4.92892159375,
            "tbsp": 14.78676478125,
            "floz": 29.5735295625,
            "cup": 236.5882365,
            "pt": 473.176473,
            "qt": 946.352946,
            "gal": 3785.411784,
        },
    ),
    (
        "speed",
        {
            "mps": 1.0,
            "kmh": 1000.0 / 3600.0,
            "mph": 1609.344 / 3600.0,
        },
    ),
    (
        "time",
        {
            "ms": 0.001,
            "s": 1.0,
            "min": 60.0,
            "h": 3600.0,
            "d": 86400.0,
            "wk": 604800.0,
        },
    ),
    (
        "area",
        {
            "sqin": 0.00064516,
            "sqft": 0.09290304,
            "sqm": 1.0,
            "acre": 4046.8564224,
            "ha": 10000.0,
        },
    ),
    (
        "pressure",
        {
            "psi": 6.894757293168361,
            "kpa": 1.0,
            "bar": 100.0,
        },
    ),
    (
        "data",
        {
            "b": 1.0,
            "kb": 1024.0,
            "mb": 1024.0**2,
            "gb": 1024.0**3,
            "tb": 1024.0**4,
        },
    ),
)

_LINEAR_UNITS: dict[str, tuple[str, float]] = {
    unit: (dim, factor)
    for dim, table in _LINEAR_GROUPS
    for unit, factor in table.items()
}


def _as_num(val: object, label: str = "operand") -> int | float:
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise ValueError(f"Expected a number for {label}.")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError(f"Non-finite number for {label}.")
    return val


def _safe_pow(base: object, exp: object) -> int | float:
    base_num = _as_num(base, "base")
    exp_num = _as_num(exp, "exponent")
    if abs(exp_num) > 1000:
        raise ValueError("Exponent exceeds safe limit.")
    if isinstance(base_num, int) and isinstance(exp_num, int) and exp_num > 0:
        too_big = (
            (abs(base_num) > 10**6 and exp_num > 20)
            or (abs(base_num) > 1 and base_num.bit_length() * exp_num > _MAX_INT_BITS)
        )
        if too_big:
            raise ValueError("Power result exceeds safe limit.")
    try:
        res: object = base_num**exp_num
    except OverflowError as exc:
        raise ValueError("Power result overflowed.") from exc
    if not isinstance(res, (int, float)) or isinstance(res, bool) or not math.isfinite(res):
        raise ValueError("Power result must be a finite real number.")
    return res


def _convert_temperature(num: float, src: str, dst: str) -> float:
    if src == "c":
        celsius = num
    elif src == "f":
        celsius = (num - 32.0) * 5.0 / 9.0
    else:
        celsius = num - 273.15
    if celsius < -273.15 - 1e-9:
        raise ValueError("Temperature cannot be below absolute zero.")
    if dst == "c":
        return celsius
    elif dst == "f":
        return celsius * 9.0 / 5.0 + 32.0
    else:
        return celsius + 273.15


def _convert(value: object, from_unit: object, to_unit: object) -> float:
    num = float(_as_num(value, "value"))
    if not isinstance(from_unit, str) or not isinstance(to_unit, str):
        raise ValueError("Units must be strings.")
    src_key = " ".join(from_unit.strip().lower().replace("-", " ").split())
    dst_key = " ".join(to_unit.strip().lower().replace("-", " ").split())
    src = _UNIT_ALIASES.get(src_key)
    dst = _UNIT_ALIASES.get(dst_key)
    if src is None or dst is None:
        unknown = from_unit if src is None else to_unit
        raise ValueError(f"Unknown unit: '{unknown}'.")
    if src in _TEMP_UNITS and dst in _TEMP_UNITS:
        result = _convert_temperature(num, src, dst)
    elif src in _LINEAR_UNITS and dst in _LINEAR_UNITS:
        src_dim, src_factor = _LINEAR_UNITS[src]
        dst_dim, dst_factor = _LINEAR_UNITS[dst]
        if src_dim != dst_dim:
            raise ValueError(f"Cannot convert between '{from_unit}' and '{to_unit}'.")
        result = num * src_factor / dst_factor
    else:
        raise ValueError(f"Cannot convert between '{from_unit}' and '{to_unit}'.")
    if not math.isfinite(result):
        raise ValueError("Converted value is not finite.")
    return result


_MATH_FUNCS: dict[str, EnvEntry] = {
    "pow": _safe_pow,
    "sqrt": math.sqrt,
    "ceil": math.ceil,
    "floor": math.floor,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "fabs": math.fabs,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "radians": math.radians,
    "degrees": math.degrees,
    "hypot": math.hypot,
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_RANDOM_FUNCS: dict[str, EnvEntry] = {
    "randint": random.randint,
    "choice": random.choice,
    "uniform": random.uniform,
    "random": random.random,
    "randrange": random.randrange,
}

_STATS_FUNCS: dict[str, EnvEntry] = {
    "mean": statistics.mean,
    "median": statistics.median,
    "stdev": statistics.stdev,
    "pstdev": statistics.pstdev,
    "mode": statistics.mode,
}

_MODULES: dict[str, dict[str, EnvEntry]] = {
    "math": _MATH_FUNCS,
    "random": _RANDOM_FUNCS,
    "statistics": _STATS_FUNCS,
}

_BIN_OPS: dict[type[ast.operator], Callable[[int | float, int | float], int | float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[int | float, int | float], bool]] = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}

_ALLOWED_CMP_OPS: tuple[type[ast.cmpop], ...] = (*_CMP_OPS, ast.Eq, ast.NotEq)


def _build_env(anchor: date) -> dict[str, EnvEntry]:
    def weekday(iso_date: str | None = None) -> str:
        target = date.fromisoformat(iso_date) if iso_date is not None else anchor
        return target.strftime("%A")

    def days_until(iso_date: str) -> int:
        return (date.fromisoformat(iso_date) - anchor).days

    def date_diff(iso_a: str, iso_b: str) -> int:
        return (date.fromisoformat(iso_b) - date.fromisoformat(iso_a)).days

    def add_days(days: int, start_iso: str | None = None) -> str:
        if not isinstance(days, int) or isinstance(days, bool) or abs(days) > 365_000:
            raise ValueError("days must be an integer within +-365000.")
        base = date.fromisoformat(start_iso) if start_iso is not None else anchor
        return (base + timedelta(days=days)).isoformat()

    return {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "convert": _convert,
        "today": anchor.isoformat,
        "weekday": weekday,
        "days_until": days_until,
        "date_diff": date_diff,
        "add_days": add_days,
        **_MATH_FUNCS,
        **_RANDOM_FUNCS,
        **_STATS_FUNCS,
    }


def _validate_ast(node: ast.AST, depth: int = 0) -> int:
    if depth > _MAX_AST_DEPTH:
        raise ValueError("Expression nesting depth exceeds limit.")
    match node:
        case ast.Constant(value=int() | float() | str() | bool() as val):
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError("Non-finite float constant is not allowed.")
            return 1
        case ast.Name(id=name) if not name.startswith("_"):
            return 1
        case ast.Attribute(value=ast.Name(id=module_name), attr=attr_name) if (
            module_name in _MODULES and attr_name in _MODULES[module_name]
        ):
            return 1
        case ast.Expression(body=body):
            children: list[ast.AST] = [body]
        case ast.UnaryOp(op=ast.UAdd() | ast.USub() | ast.Not(), operand=operand):
            children = [operand]
        case ast.Tuple(elts=elements):
            children = list(elements)
        case ast.List(elts=elements):
            children = list(elements)
        case ast.BoolOp(op=ast.And() | ast.Or(), values=values):
            children = list(values)
        case ast.BinOp(op=bin_op, left=left, right=right) if type(bin_op) in _BIN_OPS:
            children = [left, right]
        case ast.Compare(left=left, ops=ops, comparators=comparators) if all(
            isinstance(cmp_op, _ALLOWED_CMP_OPS) for cmp_op in ops
        ):
            children = [left, *comparators]
        case ast.IfExp(test=test, body=body, orelse=orelse):
            children = [test, body, orelse]
        case ast.Call(func=ast.Name() | ast.Attribute() as func_node, args=args, keywords=kws) if (
            all(not isinstance(arg, ast.Starred) for arg in args)
            and all(kw.arg for kw in kws)
        ):
            children = [func_node, *args, *(kw.value for kw in kws)]
        case _:
            raise ValueError(f"Disallowed syntax or operator: {type(node).__name__}.")
    total = 1 + sum(_validate_ast(child, depth + 1) for child in children)
    if total > _MAX_AST_NODES:
        raise ValueError("Expression is too complex.")
    return total


def _resolve(node: ast.Name | ast.Attribute, env: dict[str, EnvEntry]) -> EnvEntry:
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise ValueError(f"Unknown name: '{node.id}'.")
        return env[node.id]
    assert isinstance(node.value, ast.Name)
    return _MODULES[node.value.id][node.attr]


def _compare(cmp_op: ast.cmpop, left: CalcVal, right: CalcVal) -> bool:
    if isinstance(cmp_op, ast.Eq):
        return left == right
    if isinstance(cmp_op, ast.NotEq):
        return left != right
    return _CMP_OPS[type(cmp_op)](_as_num(left), _as_num(right))


def _eval(node: ast.AST, env: dict[str, EnvEntry]) -> CalcVal:
    match node:
        case ast.Expression(body=body):
            return _eval(body, env)
        case ast.Constant(value=int() | float() | str() | bool() as val):
            return val
        case ast.Tuple(elts=elements):
            return tuple(_eval(element, env) for element in elements)
        case ast.List(elts=elements):
            return [_eval(element, env) for element in elements]
        case ast.UnaryOp(op=uop, operand=operand):
            if isinstance(uop, ast.Not):
                return not bool(_eval(operand, env))
            num = _as_num(_eval(operand, env))
            return +num if isinstance(uop, ast.UAdd) else -num
        case ast.BinOp(op=bin_op, left=left_node, right=right_node):
            # _as_num rejects str/list/tuple, preventing sequence repetition DoS
            left_num = _as_num(_eval(left_node, env))
            right_num = _as_num(_eval(right_node, env))
            return _BIN_OPS[type(bin_op)](left_num, right_num)
        case ast.Compare(left=left_node, ops=ops, comparators=comparators):
            left = _eval(left_node, env)
            for cmp_op, comp in zip(ops, comparators, strict=True):
                right = _eval(comp, env)
                if not _compare(cmp_op, left, right):
                    return False
                left = right
            return True
        case ast.BoolOp(op=bool_op, values=values):
            is_and = isinstance(bool_op, ast.And)
            result: CalcVal = is_and
            for value_node in values:
                result = _eval(value_node, env)
                if is_and and not result:
                    return result
                if not is_and and result:
                    return result
            return result
        case ast.IfExp(test=test, body=body, orelse=orelse):
            cond = _eval(test, env)
            return _eval(body if cond else orelse, env)
        case ast.Name() | ast.Attribute():
            entry = _resolve(node, env)
            if callable(entry):
                raise ValueError("Function must be called with parentheses.")
            return entry
        case ast.Call(func=ast.Name() | ast.Attribute() as func_node, args=args, keywords=kws):
            fn = _resolve(func_node, env)
            if not callable(fn):
                raise ValueError("Object is not callable.")
            pos_args = [_eval(arg, env) for arg in args]
            kw_args = {kw.arg: _eval(kw.value, env) for kw in kws if kw.arg is not None}
            return fn(*pos_args, **kw_args)
        case _:
            raise ValueError(f"Unsupported syntax: {type(node).__name__}.")


def _validate_result(val: CalcVal) -> None:
    if isinstance(val, int) and not isinstance(val, bool) and val.bit_length() > _MAX_INT_BITS:
        raise ValueError("Result integer is too large.")
    if isinstance(val, float) and not math.isfinite(val):
        raise ValueError("Result is not finite.")
    if isinstance(val, (list, tuple)):
        for item in val:
            _validate_result(item)


def _evaluate_payload(raw: str) -> CalcVal:
    payload: object = json.loads(raw)
    if not isinstance(payload, dict) or not isinstance(payload.get("expression"), str):
        raise ValueError("Invalid worker payload.")
    expr = payload["expression"].strip()
    if not expr or len(expr) > _MAX_EXPR_LEN:
        raise ValueError(f"Expression must be 1..{_MAX_EXPR_LEN} characters.")
    today_raw = payload.get("today")
    anchor = date.fromisoformat(today_raw) if isinstance(today_raw, str) else date.today()
    tree = ast.parse(expr, mode="eval")
    _validate_ast(tree)
    val = _eval(tree, _build_env(anchor))
    _validate_result(val)
    return val


def main() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (_RLIMIT_AS_BYTES, _RLIMIT_AS_BYTES))
    resource.setrlimit(resource.RLIMIT_CPU, (_RLIMIT_CPU_SECONDS, _RLIMIT_CPU_SECONDS))
    with contextlib.suppress(OSError):
        Path("/proc/self/oom_score_adj").write_text("500", encoding="utf-8")
    try:
        value = _evaluate_payload(sys.stdin.read())
        output = json.dumps({"ok": True, "value": value}, allow_nan=False)
    except (ValueError, SyntaxError, ArithmeticError, TypeError, IndexError) as exc:
        output = json.dumps({"ok": False, "error": str(exc)}, allow_nan=False)
    sys.stdout.write(output)


if __name__ == "__main__":
    main()
