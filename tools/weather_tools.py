from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import httpx

from tools._web_utils import (
    as_finite_float,
    as_int,
    dig,
    fetch_json,
    require_positive_float,
    require_positive_int,
    resolve_api_key,
)
from tools.places_tools import PlacesClient
from tools.registry import JsonMap, ToolParam, ToolSchema, ToolSpec, require_int, require_str

_CURRENT_URL = "https://weather.googleapis.com/v1/currentConditions:lookup"
_HOURLY_URL = "https://weather.googleapis.com/v1/forecast/hours:lookup"
_DAILY_URL = "https://weather.googleapis.com/v1/forecast/days:lookup"
_VALID_KINDS = frozenset({"current", "hourly", "daily"})
_MAX_DAILY_DAYS = 10
_MAX_HOURLY_ROWS = 8
_HOURLY_STRIDE = 3
_MAX_LABEL_CHARS = 48
_MAX_COND_CHARS = 16

GET_WEATHER_TOOL_SCHEMA = ToolSchema(
    name="get_weather",
    description=(
        "Fetch current, hourly, or daily weather forecast for a place on Earth. "
        "Omit location to use home_address."
    ),
    params=(
        ToolParam("kind", "string", default="current", enum=("current", "hourly", "daily")),
        ToolParam("location", "string", default="home_address"),
        ToolParam("days", "integer", default=3),
    ),
)

type _CacheKey = tuple[str, float, float]


@dataclass(frozen=True, slots=True)
class _CacheEntry:
    expires_at: float
    payload: JsonMap


def _cap_text(text: str, limit: int) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: max(1, limit - 3)].rstrip(" ,;:-") + "..."


def _fmt_number(value: object, *, decimals: int = 0) -> str:
    num = as_finite_float(value)
    if num is None:
        return "?"
    if decimals == 0:
        rounded = round(num)
        return "0" if rounded == 0 else str(rounded)
    rendered = f"{num:.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if rendered in ("", "-0") else rendered


def _fmt_temp(value: object, *, decimals: int = 0) -> str:
    if isinstance(value, dict):
        # Proto3 omits zero degrees while retaining the unit field
        raw: object = value.get("degrees", 0.0 if "unit" in value else None)
    else:
        raw = value
    return _fmt_number(raw, decimals=decimals)


def _extract_condition(obj: object) -> str:
    text = dig(obj, "weatherCondition", "description", "text")
    if isinstance(text, str) and text.strip():
        return " ".join(text.split())
    cond_type = dig(obj, "weatherCondition", "type")
    if isinstance(cond_type, str) and cond_type.strip():
        return cond_type.strip().replace("_", " ").capitalize()
    return "Unknown"


def _extract_precip_pct(obj: object) -> int | None:
    prob = dig(obj, "precipitation", "probability")
    if not isinstance(prob, dict):
        return None
    if "percent" in prob:
        num = as_finite_float(prob["percent"])
        return round(num) if num is not None else None
    return 0 if "type" in prob else None


def _extract_wind_kmh(obj: object) -> str:
    speed = dig(obj, "wind", "speed")
    if not isinstance(speed, dict):
        return "?"
    raw: object = speed.get("value", 0.0 if "unit" in speed else None)
    return _fmt_number(raw)


def _parse_utc_offset(raw: object) -> timezone | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if cleaned.endswith("s"):
        try:
            seconds = float(cleaned[:-1])
        except ValueError:
            return None
        if math.isfinite(seconds) and abs(seconds) < 86400:
            return timezone(timedelta(seconds=seconds))
    try:
        tz = datetime.fromisoformat(f"2000-01-01T00:00{cleaned}").tzinfo
    except ValueError:
        return None
    return tz if isinstance(tz, timezone) else None


def _extract_hour_label(entry: object) -> str:
    dt = dig(entry, "displayDateTime")
    if isinstance(dt, dict) and ("hours" in dt or "day" in dt):
        # Proto3 omits hours=0 at midnight and minutes=0 on the hour
        hour = as_int(dt["hours"]) if "hours" in dt else 0
        minute = as_int(dt["minutes"]) if "minutes" in dt else 0
        if hour is not None and minute is not None and 0 <= hour <= 23 and 0 <= minute <= 59:
            return f"{hour:02d}:{minute:02d}"

    start = dig(entry, "interval", "startTime")
    if isinstance(start, str) and "T" in start:
        try:
            parsed = datetime.fromisoformat(start.replace("Z", "+00:00"))
        except ValueError:
            return "??:??"
        tz = _parse_utc_offset(dig(entry, "displayDateTime", "utcOffset"))
        if tz is not None:
            return parsed.astimezone(tz).strftime("%H:%M")
        suffix = "Z" if start.endswith("Z") else ""
        return f"{parsed.strftime('%H:%M')}{suffix}"
    return "??:??"


def _extract_date_label(entry: object) -> str:
    year = as_int(dig(entry, "displayDate", "year"))
    month = as_int(dig(entry, "displayDate", "month"))
    day = as_int(dig(entry, "displayDate", "day"))
    if year is not None and month is not None and day is not None:
        return f"{year:04d}-{month:02d}-{day:02d}"
    start = dig(entry, "interval", "startTime")
    return start[:10] if isinstance(start, str) and len(start) >= 10 else "????-??-??"


def _validate_payload(kind: str, location: str, data: JsonMap) -> None:
    if kind == "current":
        has_temp = isinstance(data.get("temperature"), dict)
        has_cond = isinstance(data.get("weatherCondition"), dict)
        if not has_temp and not has_cond:
            raise ValueError("Weather service unavailable. Try again shortly.")
        return
    key = "forecastHours" if kind == "hourly" else "forecastDays"
    raw = data.get(key)
    items = [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []
    if not items:
        raise ValueError(f"No {kind} forecast available for '{location}'.")


def _format_current(label: str, data: JsonMap) -> str:
    header = _cap_text(label, _MAX_LABEL_CHARS)
    temp = _fmt_temp(data.get("temperature"), decimals=1)
    feels = _fmt_temp(data.get("feelsLikeTemperature"), decimals=1)
    precip = _extract_precip_pct(data)
    prob = "?" if precip is None else str(precip)
    hum = _fmt_number(data.get("relativeHumidity"))
    wind_kmh = _extract_wind_kmh(data)
    return (
        f"{header}: {temp}°C (feels {feels}°C), {_extract_condition(data)}, "
        f"precip {prob}%, humidity {hum}%, wind {wind_kmh} km/h."
    )


def _format_hourly(label: str, data: JsonMap) -> str:
    raw = data.get("forecastHours")
    hours = [item for item in raw if isinstance(item, dict)] if isinstance(raw, list) else []
    # Preserve nighttime hours (never filter isDaytime); stride 24 h responses to fit tool budget
    sampled = (
        hours if len(hours) <= _MAX_HOURLY_ROWS else hours[::_HOURLY_STRIDE][:_MAX_HOURLY_ROWS]
    )
    lines = [f"Hourly ({_cap_text(label, _MAX_LABEL_CHARS)}):", "Time|Cond|Temp/Feels C|Precip%"]
    for entry in sampled:
        hour_str = _extract_hour_label(entry)
        cond = _cap_text(_extract_condition(entry), _MAX_COND_CHARS)
        temp = _fmt_temp(entry.get("temperature"))
        feels = _fmt_temp(entry.get("feelsLikeTemperature"))
        precip = _extract_precip_pct(entry)
        p_str = "-" if precip is None else f"{precip}%"
        lines.append(f"{hour_str}|{cond}|{temp}/{feels}|{p_str}")
    return "\n".join(lines)


def _fmt_day_night_precip(day_p: int | None, night_p: int | None) -> str:
    if day_p is not None and night_p is not None:
        return f"{day_p}/{night_p}%"
    if day_p is not None:
        return f"{day_p}%"
    return f"-/{night_p}%" if night_p is not None else "-"


def _format_daily(label: str, data: JsonMap, *, days: int) -> str:
    raw = data.get("forecastDays")
    entries = (
        [item for item in raw if isinstance(item, dict)][:days] if isinstance(raw, list) else []
    )
    lines = [f"Daily ({_cap_text(label, _MAX_LABEL_CHARS)}):", "Date|Day|Hi/Lo C|Precip%|Night"]
    for entry in entries:
        date_str = _extract_date_label(entry)
        day_fc, night_fc = entry.get("daytimeForecast"), entry.get("nighttimeForecast")
        day_cond = (
            _cap_text(_extract_condition(day_fc), _MAX_COND_CHARS)
            if isinstance(day_fc, dict)
            else "-"
        )
        night_cond = (
            _cap_text(_extract_condition(night_fc), _MAX_COND_CHARS)
            if isinstance(night_fc, dict)
            else "-"
        )
        precip_col = _fmt_day_night_precip(
            _extract_precip_pct(day_fc) if isinstance(day_fc, dict) else None,
            _extract_precip_pct(night_fc) if isinstance(night_fc, dict) else None,
        )
        hi = _fmt_temp(entry.get("maxTemperature"))
        lo = _fmt_temp(entry.get("minTemperature"))
        lines.append(f"{date_str}|{day_cond}|{hi}/{lo}|{precip_col}|{night_cond}")
    return "\n".join(lines)


class WeatherClient:
    def __init__(
        self,
        client: httpx.AsyncClient,
        places: PlacesClient,
        *,
        api_key: str | None = None,
        cache_ttl_s: float = 600.0,
        timeout_s: float = 6.0,
        max_cache_entries: int = 32,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        ttl = as_finite_float(cache_ttl_s)
        if ttl is None or ttl < 0.0:
            raise ValueError("cache_ttl_s must be a non-negative finite number.")
        self._client = client
        self._places = places
        self._api_key = resolve_api_key(api_key, "GOOGLE_MAPS_KEY")
        self._cache_ttl_s = ttl
        self._timeout_s = require_positive_float(timeout_s, "timeout_s")
        self._max_cache_entries = require_positive_int(max_cache_entries, "max_cache_entries")
        self._clock = clock
        self._cache: dict[_CacheKey, _CacheEntry] = {}

    async def _fetch_cached(
        self,
        kind: str,
        location: str,
        cache_key: _CacheKey,
        url: str,
        params: dict[str, str | int | float],
    ) -> JsonMap:
        now = self._clock()
        if self._cache_ttl_s > 0.0 and (cached := self._cache.get(cache_key)) is not None:
            if now < cached.expires_at:
                return cached.payload
            del self._cache[cache_key]

        data = await fetch_json(
            self._client,
            "GET",
            url,
            headers={"X-Goog-Api-Key": self._api_key},
            params=params,
            timeout_s=self._timeout_s,
            error_message="Weather service unavailable. Try again shortly.",
        )
        _validate_payload(kind, location, data)

        if self._cache_ttl_s > 0.0:
            now_after = self._clock()
            expired = [k for k, v in self._cache.items() if now_after >= v.expires_at]
            for key in expired:
                del self._cache[key]
            if cache_key not in self._cache and len(self._cache) >= self._max_cache_entries:
                del self._cache[next(iter(self._cache))]
            self._cache[cache_key] = _CacheEntry(now_after + self._cache_ttl_s, data)
        return data

    async def get_weather(
        self, kind: str = "current", location: str = "home_address", days: int = 3
    ) -> str:
        if kind not in _VALID_KINDS:
            raise ValueError(f"Unsupported weather kind '{kind}'.")
        valid_days = require_positive_int(days, "days")
        if not self._api_key:
            raise ValueError("Weather service is not configured.")

        clamped_days = min(valid_days, _MAX_DAILY_DAYS)
        geo = await self._places.geocode(location)
        params: dict[str, str | int | float] = {
            "location.latitude": geo.latitude,
            "location.longitude": geo.longitude,
            "unitsSystem": "METRIC",
            "languageCode": "en",
        }
        if kind == "current":
            url = _CURRENT_URL
        elif kind == "hourly":
            url = _HOURLY_URL
            params["hours"] = 24
            params["pageSize"] = 24
        else:
            # Always fetch max 10 days so follow-up daily requests (e.g. 3 -> 7) hit RAM cache
            url = _DAILY_URL
            params["days"] = _MAX_DAILY_DAYS
            params["pageSize"] = _MAX_DAILY_DAYS

        cache_key: _CacheKey = (kind, round(geo.latitude, 3), round(geo.longitude, 3))
        data = await self._fetch_cached(kind, location, cache_key, url, params)
        if kind == "current":
            return _format_current(geo.formatted_address, data)
        if kind == "hourly":
            return _format_hourly(geo.formatted_address, data)
        return _format_daily(geo.formatted_address, data, days=clamped_days)

    async def _handle_get_weather(self, args: dict[str, object]) -> str:
        location = require_str(args, "location", default="home_address").strip() or "home_address"
        return await self.get_weather(
            kind=require_str(args, "kind", default="current"),
            location=location,
            days=require_int(args, "days", default=3),
        )

    def tool_spec(self) -> ToolSpec:
        return GET_WEATHER_TOOL_SCHEMA.bind(self._handle_get_weather)
