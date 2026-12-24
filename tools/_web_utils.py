from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Literal

import httpx

from tools.registry import JsonMap


def dig(mapping: object, *keys: str) -> object:
    cur = mapping
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def as_int(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def as_finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        num = float(value)
    except OverflowError:
        return None
    return num if math.isfinite(num) else None


def require_positive_float(value: float, label: str) -> float:
    num = as_finite_float(value)
    if num is None or num <= 0:
        raise ValueError(f"{label} must be a positive finite number.")
    return num


def require_positive_int(value: int, label: str) -> int:
    num = as_int(value)
    if num is None or num <= 0:
        raise ValueError(f"{label} must be a positive integer.")
    return num


def resolve_api_key(explicit: str | None, env_var: str) -> str:
    raw = os.environ.get(env_var, "") if explicit is None else explicit
    return raw.strip()


async def fetch_json(
    client: httpx.AsyncClient,
    method: Literal["GET", "POST"],
    url: str,
    *,
    error_message: str,
    params: Mapping[str, str | int | float] | None = None,
    headers: Mapping[str, str] | None = None,
    json_body: JsonMap | None = None,
    timeout_s: float = 6.0,
) -> JsonMap:
    # Suppress exception chaining so httpx URLs or headers containing API keys never leak
    try:
        response = await client.request(
            method,
            url,
            params=params,
            headers=headers,
            json=json_body,
            timeout=timeout_s,
        )
        response.raise_for_status()
        raw: object = response.json()
    except (httpx.HTTPError, ValueError):
        raise ValueError(error_message) from None

    if not isinstance(raw, dict):
        raise ValueError(error_message)
    return {k: v for k, v in raw.items() if isinstance(k, str)}
